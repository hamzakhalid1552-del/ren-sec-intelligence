"""Comparative Analyst agent.

Risk evolution between two fiscal years is computed in two passes:

1. **Deterministic diff** (Python, embeddings + cosine):
   embed every Risk in each year, greedily match each current risk to its
   nearest prior risk; matches above `_MATCH_THRESHOLD` are considered the
   same risk (unchanged if text identical, reworded otherwise). Unmatched
   current risks → "added"; unmatched prior risks → "removed".

2. **LLM narrative** (Ollama, JSON-mode):
   the LLM is given the *result* of the deterministic diff and writes a
   2-4 sentence narrative. It does not re-do the diff — that would
   reintroduce the very hallucination problem we're avoiding.

Splitting the work this way means the structural claims ("2 added, 1
removed") are math, not generation, and the narrative is the only thing
that needs auditing for tone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from ren_sec.agents.llm import OllamaJSONClient
from ren_sec.agents.schemas import EvolutionReport, Risk, RiskChange
from ren_sec.retrieval.embeddings import Embedder

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

# Cosine similarity ≥ this means "same underlying risk".
_MATCH_THRESHOLD = 0.85
# Above this, the two descriptions are close enough that we mark "unchanged"
# rather than "reworded" (no narrative-worthy change).
_UNCHANGED_THRESHOLD = 0.97


class _NarrativeOutput(BaseModel):
    """LLM-facing schema for the narrative summary."""

    narrative: str = Field(min_length=20, max_length=2000)


_NARRATIVE_SYSTEM = """You write concise, fact-grounded summaries of how a public
company's SEC 10-K Risk Factors evolved between two fiscal years. You will receive
the result of a deterministic diff — added, removed, reworded, and unchanged
risks — and your job is ONLY to narrate it in 2-4 sentences.

Rules:
- Do not invent risks not listed in the diff.
- Do not change the categorization of any risk.
- Mention specific risk titles where useful, in quotes.
- Be brief. Skip "unchanged" — the reader cares about deltas."""


class Analyst:
    """Produces an EvolutionReport for one (current, prior) year pair."""

    def __init__(
        self,
        llm: OllamaJSONClient | None = None,
        embedder: Embedder | None = None,
        match_threshold: float = _MATCH_THRESHOLD,
    ) -> None:
        self._llm = llm or OllamaJSONClient()
        self._embedder = embedder or Embedder()
        self._threshold = match_threshold

    def compare(
        self,
        *,
        ticker: str,
        current_year: int,
        prior_year: int,
        current_risks: list[Risk],
        prior_risks: list[Risk],
    ) -> EvolutionReport:
        changes = self._diff(current_risks, prior_risks)
        narrative = self._write_narrative(ticker, current_year, prior_year, changes)
        return EvolutionReport(
            ticker=ticker,
            current_year=current_year,
            prior_year=prior_year,
            changes=changes,
            narrative=narrative,
        )

    # --- deterministic diff -------------------------------------------------

    def _diff(self, current: list[Risk], prior: list[Risk]) -> list[RiskChange]:
        if not current and not prior:
            return []
        # No prior comparison possible — everything is "added" by definition.
        if not prior:
            return [RiskChange(kind="added", current_risk=r) for r in current]
        # Filing was discontinued / no current data — everything "removed".
        if not current:
            return [RiskChange(kind="removed", prior_risk=r) for r in prior]

        cur_emb = self._embed_risks(current)
        prior_emb = self._embed_risks(prior)
        # Both matrices are L2-normalized, so the dot product is cosine.
        sim = cur_emb @ prior_emb.T

        matched_prior_ix: set[int] = set()
        changes: list[RiskChange] = []

        for i, cur in enumerate(current):
            j = int(sim[i].argmax())
            score = float(sim[i, j])
            if score >= self._threshold and j not in matched_prior_ix:
                matched_prior_ix.add(j)
                kind = (
                    "unchanged"
                    if score >= _UNCHANGED_THRESHOLD
                    and _descriptions_match(cur, prior[j])
                    else "reworded"
                )
                changes.append(
                    RiskChange(
                        kind=kind,
                        current_risk=cur,
                        prior_risk=prior[j],
                        similarity=score,
                    )
                )
            else:
                changes.append(RiskChange(kind="added", current_risk=cur))

        for j, p in enumerate(prior):
            if j not in matched_prior_ix:
                changes.append(RiskChange(kind="removed", prior_risk=p))

        return changes

    def _embed_risks(self, risks: list[Risk]) -> np.ndarray:
        texts = [f"{r.title}. {r.description}" for r in risks]
        return self._embedder.encode_passages(texts)

    # --- narrative ----------------------------------------------------------

    def _write_narrative(
        self,
        ticker: str,
        current_year: int,
        prior_year: int,
        changes: list[RiskChange],
    ) -> str:
        added = [c for c in changes if c.kind == "added"]
        removed = [c for c in changes if c.kind == "removed"]
        reworded = [c for c in changes if c.kind == "reworded"]
        unchanged = [c for c in changes if c.kind == "unchanged"]

        prompt = _build_narrative_prompt(
            ticker, current_year, prior_year, added, removed, reworded, len(unchanged)
        )
        result = self._llm.generate_json(
            user_prompt=prompt,
            schema=_NarrativeOutput,
            system=_NARRATIVE_SYSTEM,
        )
        return result.narrative


def _descriptions_match(a: Risk, b: Risk) -> bool:
    """True if titles match (loosely) and descriptions are near-identical."""
    return a.title.strip().lower() == b.title.strip().lower() and (
        a.description.strip().lower() == b.description.strip().lower()
    )


def _build_narrative_prompt(
    ticker: str,
    current_year: int,
    prior_year: int,
    added: list[RiskChange],
    removed: list[RiskChange],
    reworded: list[RiskChange],
    unchanged_count: int,
) -> str:
    def _bullets(items: list[RiskChange], side: str) -> str:
        if not items:
            return "(none)"
        out = []
        for c in items:
            risk = c.current_risk if side == "current" else c.prior_risk
            assert risk is not None
            out.append(f"- [{risk.category.value}] {risk.title}")
        return "\n".join(out)

    def _reworded_bullets(items: list[RiskChange]) -> str:
        if not items:
            return "(none)"
        out = []
        for c in items:
            assert c.current_risk is not None and c.prior_risk is not None
            sim = c.similarity if c.similarity is not None else 0.0
            out.append(
                f"- [{c.current_risk.category.value}] "
                f'"{c.prior_risk.title}" → "{c.current_risk.title}" '
                f"(similarity {sim:.2f})"
            )
        return "\n".join(out)

    return (
        f"Ticker: {ticker}\n"
        f"Comparing FY{current_year} (current) against FY{prior_year} (prior).\n\n"
        f"ADDED risks ({len(added)}):\n{_bullets(added, 'current')}\n\n"
        f"REMOVED risks ({len(removed)}):\n{_bullets(removed, 'prior')}\n\n"
        f"REWORDED risks ({len(reworded)}):\n{_reworded_bullets(reworded)}\n\n"
        f"UNCHANGED risks: {unchanged_count}\n\n"
        f"Write a 2-4 sentence narrative describing how this company's risk "
        f"disclosure evolved between these two years."
    )
