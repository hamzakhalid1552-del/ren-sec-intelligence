"""Tests for the Structurer agent.

Uses a stub LLM that returns predetermined risks per chunk so we can
verify aggregation, dedup, and id assignment without invoking Ollama.
"""

from __future__ import annotations

import json
from itertools import cycle

from ren_sec.agents.llm import OllamaJSONClient
from ren_sec.agents.schemas import RiskCategory
from ren_sec.agents.structurer import Structurer
from ren_sec.ingest.chunker import Chunk


def _chunk(text: str, idx: int = 0) -> Chunk:
    return Chunk(
        chunk_id=f"c-{idx}",
        ticker="X",
        accession_number="acc-1",
        fiscal_year=2024,
        section="1A",
        char_start=idx * 1000,
        char_end=idx * 1000 + len(text),
        text=text,
    )


class _StubOllama:
    """Returns a queue of canned JSON responses."""

    def __init__(self, responses: list[dict]) -> None:
        self._iter = cycle(responses)

    def chat(self, *, model, messages, format, options):
        return {"message": {"content": json.dumps(next(self._iter))}}


def test_structurer_aggregates_risks_across_chunks():
    responses = [
        {
            "risks": [
                {
                    "category": "cybersecurity",
                    "title": "Cyber attacks could disrupt systems",
                    "description": "Bad actors may breach our defenses and cause harm.",
                    "source_span": "bad actors may breach our defenses and cause harm",
                }
            ]
        },
        {
            "risks": [
                {
                    "category": "supply_chain",
                    "title": "Component shortages could limit production",
                    "description": "Concentrated suppliers create exposure to disruption.",
                    "source_span": "concentrated suppliers create exposure to disruption",
                }
            ]
        },
    ]
    llm = OllamaJSONClient(client=_StubOllama(responses))
    structurer = Structurer(llm=llm)

    risks = structurer.structure_filing([_chunk("a", 0), _chunk("b", 1)])
    assert len(risks) == 2
    assert {r.category for r in risks} == {RiskCategory.CYBERSECURITY, RiskCategory.SUPPLY_CHAIN}
    assert all(len(r.risk_id) >= 8 for r in risks)
    assert len({r.risk_id for r in risks}) == len(risks)


def test_structurer_dedupes_near_duplicate_titles():
    responses = [
        {
            "risks": [
                {
                    "category": "cybersecurity",
                    "title": "Cyber attacks could compromise systems",
                    "description": "Short.",
                    "source_span": "cyber attacks could compromise our systems",
                }
            ]
        },
        {
            "risks": [
                {
                    "category": "cybersecurity",
                    # Near-duplicate (token-set equal); keep the longer description.
                    "title": "Cyber attacks compromise systems could",
                    "description": "Much longer description with more detail about the attack vector.",
                    "source_span": "cyber attacks could compromise our systems",
                }
            ]
        },
    ]
    llm = OllamaJSONClient(client=_StubOllama(responses))
    structurer = Structurer(llm=llm)

    risks = structurer.structure_filing([_chunk("a", 0), _chunk("b", 1)])
    assert len(risks) == 1
    assert "longer description" in risks[0].description.lower()


def test_structurer_handles_empty_chunks_response():
    responses = [{"risks": []}, {"risks": []}]
    llm = OllamaJSONClient(client=_StubOllama(responses))
    structurer = Structurer(llm=llm)

    risks = structurer.structure_filing([_chunk("intro", 0), _chunk("nothing", 1)])
    assert risks == []


def test_structurer_drops_drafts_with_invalid_source_span():
    """A single malformed draft must not crash the whole batch.

    Regression test for the bug that killed a 13-minute NVDA eval at the
    final dedup step because the LLM returned a 19-char source_span on
    chunk 26 of 26. Behavior we want: log a warning, drop that risk,
    keep everything else.
    """
    responses = [
        {
            "risks": [
                {
                    "category": "operational",
                    "title": "Good risk with valid span",
                    "description": "Long enough description for validation.",
                    "source_span": "this span is plenty long enough to validate",
                },
                {
                    "category": "supply_chain",
                    "title": "Bad risk with too-short span",
                    "description": "Long enough description for validation.",
                    "source_span": "tiny",  # under any reasonable min_length
                },
            ]
        }
    ]
    llm = OllamaJSONClient(client=_StubOllama(responses))
    structurer = Structurer(llm=llm)

    risks = structurer.structure_filing([_chunk("a", 0)])
    titles = [r.title for r in risks]
    assert "Good risk with valid span" in titles
    assert "Bad risk with too-short span" not in titles
