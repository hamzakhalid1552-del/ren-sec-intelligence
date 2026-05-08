"""Structurer agent — converts raw Item 1A text into typed Risk objects.

Why chunk-by-chunk: a full Item 1A section is 60–90k characters. Even
llama3.1:8b at 32k context will struggle to enumerate every risk reliably
in a single shot. We instead prompt one chunk at a time (each ~800 chars,
typically 1–3 risks) and aggregate.

Why we generate `risk_id` ourselves instead of trusting the LLM:
identifiers must be stable and unique for the Auditor and the Analyst's
diff to refer to the same object. The model has no incentive to produce
unique ids and tends to repeat or omit them.
"""

from __future__ import annotations

import logging
from uuid import uuid4

from pydantic import BaseModel
from rapidfuzz import fuzz

from ren_sec.agents.llm import LLMValidationError, OllamaJSONClient
from ren_sec.agents.schemas import Risk, RiskCategory, SeverityLevel
from ren_sec.ingest.chunker import Chunk

log = logging.getLogger(__name__)

# Two titles whose token-set similarity exceeds this are treated as duplicates.
_DEDUPE_TITLE_THRESHOLD = 88


class _RiskDraft(BaseModel):
    """LLM-facing risk shape (no risk_id; we generate that)."""

    category: RiskCategory
    title: str
    description: str
    source_span: str
    severity_signal: SeverityLevel | None = None


class _StructuredChunk(BaseModel):
    """Wrapper schema returned per chunk."""

    risks: list[_RiskDraft]


_SYSTEM_PROMPT = """You are a financial risk analyst extracting discrete risks from
SEC 10-K Item 1A: Risk Factors text. For each risk in the passage, identify:

- category: choose ONLY from this taxonomy:
  operational, financial, regulatory, cybersecurity, supply_chain,
  legal, geopolitical, climate, technology, macro
- title: a short headline (under 100 chars), no period at the end
- description: a 1-3 sentence summary in your own words
- source_span: the verbatim text fragment from the passage (40-400 chars)
  that supports this risk. This MUST be an exact substring of the passage.
- severity_signal: optional ("low", "medium", "high"); omit if unclear

If the passage describes no concrete risks (e.g. it is an intro paragraph),
return {"risks": []}. Do not invent risks. Do not paraphrase the source_span."""


class Structurer:
    """Extracts a typed list of Risks from chunked Item 1A text."""

    def __init__(self, llm: OllamaJSONClient | None = None) -> None:
        self._llm = llm or OllamaJSONClient()

    def structure_filing(self, chunks: list[Chunk]) -> list[Risk]:
        """Run the LLM over every chunk and return a deduplicated risk list."""
        all_drafts: list[tuple[Chunk, _RiskDraft]] = []
        for chunk in chunks:
            try:
                result = self._llm.generate_json(
                    user_prompt=f"Passage:\n\n{chunk.text}",
                    schema=_StructuredChunk,
                    system=_SYSTEM_PROMPT,
                )
            except LLMValidationError as e:
                log.warning("Skipping chunk %s due to LLM failure: %s", chunk.chunk_id, e)
                continue
            for draft in result.risks:
                all_drafts.append((chunk, draft))

        return _dedupe_and_assign_ids(all_drafts)


def _dedupe_and_assign_ids(drafts: list[tuple[Chunk, _RiskDraft]]) -> list[Risk]:
    """Merge near-duplicate titles, keep the longer description, then assign ids.

    Drafts whose final Risk fails Pydantic validation (e.g. a too-short
    `source_span`) are skipped with a warning rather than crashing the whole
    batch. A single LLM hiccup at chunk 26 of 26 should not throw away
    structurally-sound results from the other 25 chunks.
    """
    kept: list[tuple[Chunk, _RiskDraft]] = []
    for chunk, draft in drafts:
        merged = False
        for i, (_, existing) in enumerate(kept):
            if fuzz.token_set_ratio(draft.title, existing.title) >= _DEDUPE_TITLE_THRESHOLD:
                # Prefer the entry with the longer description as the canonical form.
                if len(draft.description) > len(existing.description):
                    kept[i] = (chunk, draft)
                merged = True
                break
        if not merged:
            kept.append((chunk, draft))

    out: list[Risk] = []
    for _, draft in kept:
        try:
            out.append(
                Risk(
                    risk_id=uuid4().hex[:12],
                    category=draft.category,
                    title=draft.title.strip().rstrip("."),
                    description=draft.description.strip(),
                    source_span=draft.source_span.strip(),
                    severity_signal=draft.severity_signal,
                )
            )
        except Exception as e:  # noqa: BLE001 — Pydantic ValidationError or otherwise
            log.warning(
                "Dropping malformed risk draft (title=%r): %s",
                draft.title[:80],
                e,
            )
    return out
