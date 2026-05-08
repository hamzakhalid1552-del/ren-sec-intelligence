"""Orchestrator — explicit finite state machine that runs a full job.

States:

    PENDING
       │
       ▼
    FETCHING       (per filing: EDGAR → primary doc HTML)
       │
       ▼
    EXTRACTING     (Item 1A locator + noise filter)
       │
       ▼
    INDEXING       (chunker → embeddings → Chroma upsert)
       │
       ▼
    SELECTING      (theme-driven retrieval picks ~20 informative chunks)
       │
       ▼
    STRUCTURING ───┐  (LLM produces a list[Risk] over selected chunks)
       │           │
       ▼           │ retry ≤ max_audit_retries
    AUDITING       │  (source-grounding verification)
       │   reject ─┘
       │ accept
       ▼
    ANALYZING       (run after every year is structured)
       │
       ▼
    DONE

The retry edge from AUDITING → STRUCTURING is the differentiator. Without
it, the system is "structurer's word against the filing" and any
hallucination ships. With it, every claim has been ground-truthed.

Why no LangGraph: control flow this small benefits from being explicit and
greppable. Adding a framework would hide the exact thing we want reviewers
to see.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import contextmanager
from uuid import uuid4

from ren_sec.agents.analyst import Analyst
from ren_sec.agents.auditor import Auditor
from ren_sec.agents.schemas import EvolutionReport, JobState, Risk
from ren_sec.agents.structurer import Structurer
from ren_sec.ingest.chunker import Chunk, chunk_section
from ren_sec.ingest.edgar import EdgarClient, FilingRef
from ren_sec.ingest.extractor import extract_item_1a
from ren_sec.retrieval.pipeline import RetrievalPipeline
from ren_sec.retrieval.selector import ThemeSelector

log = logging.getLogger(__name__)

EventCallback = Callable[[JobState], None]


class Orchestrator:
    """Coordinates ingest → structure → audit → analyze for a single ticker."""

    def __init__(
        self,
        edgar: EdgarClient | None = None,
        retrieval: RetrievalPipeline | None = None,
        selector: ThemeSelector | None = None,
        structurer: Structurer | None = None,
        auditor: Auditor | None = None,
        analyst: Analyst | None = None,
        max_audit_retries: int = 2,
        top_k_per_theme: int = 3,
    ) -> None:
        # Each component is constructed lazily so tests can inject doubles
        # without paying for model loads.
        self._edgar = edgar or EdgarClient()
        self._retrieval = retrieval or RetrievalPipeline()
        self._selector = selector or ThemeSelector(self._retrieval)
        self._structurer = structurer or Structurer()
        self._auditor = auditor or Auditor()
        self._analyst = analyst or Analyst()
        self._max_audit_retries = max_audit_retries
        self._top_k_per_theme = top_k_per_theme

    def run(
        self,
        ticker: str,
        *,
        years_back: int = 3,
        on_event: EventCallback | None = None,
    ) -> JobState:
        """Execute the full pipeline for `ticker` and return the final state."""
        state = JobState(job_id=uuid4().hex[:12], ticker=ticker.upper())
        emit = _emitter(on_event, state)

        try:
            filings = self._list_filings(state, ticker, years_back, emit)
            for f in filings:
                self._process_filing(state, f, emit)
            self._analyze_evolution(state, emit)
            state.status = "done"
            state.current_step = "completed"
            state.touch()
            emit()
        except Exception as exc:
            log.exception("Job %s failed", state.job_id)
            state.status = "error"
            state.error = f"{type(exc).__name__}: {exc}"
            state.touch()
            emit()
            raise

        return state

    # --- per-state methods --------------------------------------------------

    def _list_filings(
        self,
        state: JobState,
        ticker: str,
        years_back: int,
        emit: Callable[[], None],
    ) -> list[FilingRef]:
        with _step(state, "fetching", f"resolving last {years_back} 10-K filings", emit):
            return self._edgar.list_10k_filings(ticker, limit=years_back)

    def _process_filing(
        self,
        state: JobState,
        filing: FilingRef,
        emit: Callable[[], None],
    ) -> None:
        with _step(state, "fetching", f"FY{filing.fiscal_year} primary document", emit):
            html = self._edgar.fetch_filing_document(filing)

        with _step(state, "extracting", f"FY{filing.fiscal_year} Item 1A", emit):
            extracted = extract_item_1a(html)

        with _step(state, "indexing", f"FY{filing.fiscal_year} chunks → Chroma", emit):
            chunks = chunk_section(
                extracted.text,
                ticker=filing.ticker,
                accession_number=filing.accession_number,
                fiscal_year=filing.fiscal_year,
            )
            self._retrieval.store.upsert(chunks)

        with _step(
            state,
            "selecting",
            f"FY{filing.fiscal_year} themed chunks (top {self._top_k_per_theme}/theme)",
            emit,
        ):
            selected = self._selector.select(
                ticker=filing.ticker,
                fiscal_year=filing.fiscal_year,
                top_k_per_theme=self._top_k_per_theme,
            )
            log.info(
                "FY%d: selected %d unique chunks from %d total",
                filing.fiscal_year,
                len(selected),
                len(chunks),
            )

        risks = self._structure_with_audit(state, filing, selected, extracted.text, emit)
        state.risks_by_year[filing.fiscal_year] = risks

    def _structure_with_audit(
        self,
        state: JobState,
        filing: FilingRef,
        chunks: list[Chunk],
        source_text: str,
        emit: Callable[[], None],
    ) -> list[Risk]:
        """Run Structurer → Auditor with bounded retries.

        The accepted risks for the year are whatever survives the final audit
        — i.e. rejected `risk_id`s are filtered out. If the model is producing
        ungrounded claims faster than the auditor can reject them after
        max_audit_retries attempts, we ship the grounded subset rather than
        fail the whole job.
        """
        risks: list[Risk] = []
        verdict = None
        for attempt in range(self._max_audit_retries + 1):
            with _step(
                state,
                "structuring",
                f"FY{filing.fiscal_year} (attempt {attempt + 1})",
                emit,
            ):
                risks = self._structurer.structure_filing(chunks)

            with _step(state, "auditing", f"FY{filing.fiscal_year}", emit):
                verdict = self._auditor.audit_risks(risks, source_text)

            if verdict.accepted:
                break
            state.audit_retries = attempt + 1
            log.info(
                "Audit rejected %d/%d risks for FY%d; retry %d/%d",
                len(verdict.rejected_claim_ids),
                len(risks),
                filing.fiscal_year,
                attempt + 1,
                self._max_audit_retries,
            )

        # Persist verdict + filter out any risks the auditor still rejects.
        assert verdict is not None
        state.audits_by_year[filing.fiscal_year] = verdict
        rejected = set(verdict.rejected_claim_ids)
        return [r for r in risks if r.risk_id not in rejected]

    def _analyze_evolution(
        self,
        state: JobState,
        emit: Callable[[], None],
    ) -> None:
        with _step(state, "analyzing", "year-over-year risk evolution", emit):
            years = sorted(state.risks_by_year.keys(), reverse=True)
            reports: list[EvolutionReport] = []
            for current, prior in zip(years, years[1:], strict=False):
                report = self._analyst.compare(
                    ticker=state.ticker,
                    current_year=current,
                    prior_year=prior,
                    current_risks=state.risks_by_year[current],
                    prior_risks=state.risks_by_year[prior],
                )
                reports.append(report)
            state.evolution = reports


# --- helpers ----------------------------------------------------------------


def _emitter(callback: EventCallback | None, state: JobState) -> Callable[[], None]:
    if callback is None:
        return lambda: None

    def emit() -> None:
        try:
            callback(state)
        except Exception:  # pragma: no cover - never let a bad callback halt the FSM
            log.exception("on_event callback raised; ignoring")

    return emit


@contextmanager
def _step(state: JobState, status: str, label: str, emit: Callable[[], None]):
    state.status = status  # type: ignore[assignment]
    state.current_step = label
    state.touch()
    emit()
    yield
