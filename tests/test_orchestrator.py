"""Tests for the Orchestrator state machine.

Every component is replaced by a mock so we can drive the FSM through its
states without touching EDGAR, Chroma, or Ollama. The mocks track call
order so we can assert state transitions and retry semantics.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

import pytest

from ren_sec.agents.orchestrator import Orchestrator
from ren_sec.agents.schemas import (
    AuditVerdict,
    EvolutionReport,
    JobState,
    Risk,
    RiskCategory,
    RiskChange,
)
from ren_sec.ingest.chunker import Chunk
from ren_sec.ingest.edgar import FilingRef
from ren_sec.ingest.extractor import ExtractionResult


def _filing(year: int) -> FilingRef:
    return FilingRef(
        ticker="X",
        cik=12345,
        accession_number=f"0000012345-{year - 2000:02d}-000001",
        form="10-K",
        filing_date=date(year + 1, 1, 31),
        report_date=date(year, 12, 31),
        primary_document=f"x-{year}.htm",
        fiscal_year=year,
    )


def _risk(rid: str, category: RiskCategory = RiskCategory.OPERATIONAL) -> Risk:
    return Risk(
        risk_id=rid,
        category=category,
        title=f"Risk {rid}",
        description="A description of the risk that is sufficiently long.",
        source_span="x" * 30,
    )


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="c1",
            ticker="X",
            accession_number="acc",
            fiscal_year=2024,
            section="1A",
            char_start=0,
            char_end=100,
            text="A risk paragraph that is at least a hundred chars long for sanity.",
        )
    ]


def _build_orch(
    *,
    audit_verdicts: list[AuditVerdict],
    risks_per_call: list[list[Risk]] | None = None,
    extracted_text: str = "x" * 3000,
    filings: list[FilingRef] | None = None,
) -> tuple[Orchestrator, dict]:
    """Construct an Orchestrator with mocked dependencies."""

    edgar = MagicMock()
    edgar.list_10k_filings.return_value = filings or [_filing(2024), _filing(2023)]
    edgar.fetch_filing_document.return_value = "<html>raw filing</html>"

    retrieval = MagicMock()
    retrieval.store.upsert.return_value = 1

    selector = MagicMock()
    selector.select.return_value = _chunks()

    structurer = MagicMock()
    if risks_per_call is None:
        # Default: one risk per call, named after the call index.
        risks_per_call = [[_risk(f"r-{i}")] for i in range(10)]
    structurer.structure_filing.side_effect = risks_per_call

    auditor = MagicMock()
    auditor.audit_risks.side_effect = audit_verdicts

    analyst = MagicMock()
    analyst.compare.return_value = EvolutionReport(
        ticker="X",
        current_year=2024,
        prior_year=2023,
        changes=[RiskChange(kind="added", current_risk=_risk("any"))],
        narrative="Stub narrative covering the period of interest.",
    )

    orch = Orchestrator(
        edgar=edgar,
        retrieval=retrieval,
        selector=selector,
        structurer=structurer,
        auditor=auditor,
        analyst=analyst,
    )

    # Patch the module-level helpers used inside the FSM that we don't want
    # to actually invoke (HTML parsing, real chunker).
    import ren_sec.agents.orchestrator as orch_mod

    monkeypatched = {
        "extract_item_1a": orch_mod.extract_item_1a,
        "chunk_section": orch_mod.chunk_section,
    }
    orch_mod.extract_item_1a = lambda html: ExtractionResult(  # type: ignore[assignment]
        text=extracted_text, source_chars=len(extracted_text),
        cleaned_chars=len(extracted_text), method="regex",
    )
    orch_mod.chunk_section = lambda *a, **kw: _chunks()  # type: ignore[assignment]

    mocks = {
        "edgar": edgar, "retrieval": retrieval, "selector": selector,
        "structurer": structurer, "auditor": auditor, "analyst": analyst,
        "_module": orch_mod, "_orig": monkeypatched,
    }
    return orch, mocks


def _restore(mocks: dict) -> None:
    mod = mocks["_module"]
    for name, fn in mocks["_orig"].items():
        setattr(mod, name, fn)


def test_happy_path_emits_each_state_in_order():
    accepted = AuditVerdict(accepted=True, reason="ok")
    orch, mocks = _build_orch(audit_verdicts=[accepted, accepted])
    try:
        seen: list[str] = []
        state = orch.run("X", years_back=2, on_event=lambda s: seen.append(s.status))
        assert state.status == "done"
        # Status sequence must include each FSM stage at least once, in order.
        wanted = ["fetching", "extracting", "indexing", "selecting", "structuring", "auditing", "analyzing", "done"]
        for w in wanted:
            assert w in seen, f"missing status {w!r} in {seen}"
        # 'done' is the last status emitted.
        assert seen[-1] == "done"
    finally:
        _restore(mocks)


def test_audit_failure_triggers_structurer_retry():
    rejected = AuditVerdict(accepted=False, rejected_claim_ids=["r-0"], reason="bad")
    accepted = AuditVerdict(accepted=True, reason="ok")
    # First filing audits: reject then accept (1 retry). Second filing audits: accept.
    orch, mocks = _build_orch(audit_verdicts=[rejected, accepted, accepted])
    try:
        state = orch.run("X", years_back=2)
        # First filing's structurer was called twice (initial + retry).
        # Second filing's structurer once. Total: 3.
        assert mocks["structurer"].structure_filing.call_count == 3
        assert state.audit_retries == 1
        assert state.status == "done"
    finally:
        _restore(mocks)


def test_audit_failures_exceed_max_retries_keep_grounded_subset():
    # Every audit rejects "r-bad"; max_audit_retries=2 means 3 attempts total.
    bad = AuditVerdict(accepted=False, rejected_claim_ids=["r-bad"], reason="bad")
    risks_per_call = [[_risk("r-good"), _risk("r-bad")]] * 6
    orch, mocks = _build_orch(
        audit_verdicts=[bad] * 6,
        risks_per_call=risks_per_call,
    )
    try:
        state = orch.run("X", years_back=2)
        # Job completes (best-effort) — only grounded risks survive.
        assert state.status == "done"
        for risks in state.risks_by_year.values():
            assert all(r.risk_id == "r-good" for r in risks)
    finally:
        _restore(mocks)


def test_error_in_fetch_marks_state_error_and_reraises():
    orch, mocks = _build_orch(audit_verdicts=[AuditVerdict(accepted=True)])
    mocks["edgar"].list_10k_filings.side_effect = LookupError("ticker missing")
    try:
        with pytest.raises(LookupError):
            orch.run("ZZZ", years_back=1)
    finally:
        _restore(mocks)


def test_evolution_runs_on_consecutive_year_pairs():
    orch, mocks = _build_orch(
        audit_verdicts=[AuditVerdict(accepted=True)] * 3,
        filings=[_filing(2024), _filing(2023), _filing(2022)],
    )
    try:
        state = orch.run("X", years_back=3)
        # Two evolution reports: 2024 vs 2023 and 2023 vs 2022.
        assert mocks["analyst"].compare.call_count == 2
        assert len(state.evolution) == 2
    finally:
        _restore(mocks)


def test_callback_receives_evolving_state_object():
    orch, mocks = _build_orch(audit_verdicts=[AuditVerdict(accepted=True)] * 2)
    try:
        states_seen: list[JobState] = []
        orch.run("X", years_back=2, on_event=lambda s: states_seen.append(s.model_copy()))
        # Each event was a real JobState snapshot.
        assert all(isinstance(s, JobState) for s in states_seen)
        # Steps include human-readable labels.
        labels = {s.current_step for s in states_seen}
        assert any("FY2024" in label for label in labels)
    finally:
        _restore(mocks)
