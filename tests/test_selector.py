"""Tests for ThemeSelector — uses a fake pipeline so no embeddings are loaded."""

from __future__ import annotations

from unittest.mock import MagicMock

from ren_sec.agents.schemas import RiskCategory
from ren_sec.ingest.chunker import Chunk
from ren_sec.retrieval.selector import THEME_QUERIES, ThemeSelector
from ren_sec.retrieval.store import RetrievedChunk


def _chunk(cid: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        ticker="AAPL",
        accession_number="acc",
        fiscal_year=2024,
        section="1A",
        char_start=0,
        char_end=500,
        text="x" * 500,
    )


def _retrieved(cid: str, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(chunk=_chunk(cid), score=score)


def test_every_risk_category_has_a_theme_query():
    # Closed-enum coverage: if a new category is added, the selector must be
    # updated too. This test makes that requirement loud.
    assert set(THEME_QUERIES.keys()) == set(RiskCategory)


def test_select_unions_top_k_across_themes():
    pipeline = MagicMock()
    pipeline.search.return_value = [
        _retrieved("a"),
        _retrieved("b"),
        _retrieved("c"),
    ]
    selector = ThemeSelector(pipeline)

    chunks = selector.select(ticker="AAPL", fiscal_year=2024, top_k_per_theme=3)

    assert pipeline.search.call_count == len(THEME_QUERIES)
    # Every theme returns the same 3 chunks; dedup yields exactly 3.
    assert len(chunks) == 3
    assert {c.chunk_id for c in chunks} == {"a", "b", "c"}


def test_select_dedupes_overlapping_results_across_themes():
    """When two themes hit the same chunk, the chunk appears only once."""
    pipeline = MagicMock()
    counter = {"i": 0}

    def search_side_effect(*_, **__):
        counter["i"] += 1
        # Each theme returns one unique + one shared chunk.
        return [_retrieved(f"u-{counter['i']}"), _retrieved("shared")]

    pipeline.search.side_effect = search_side_effect
    selector = ThemeSelector(pipeline)

    chunks = selector.select(ticker="X", fiscal_year=2024)
    ids = [c.chunk_id for c in chunks]

    # 'shared' appears at most once across all themes.
    assert ids.count("shared") == 1
    # All unique-per-theme ids appear exactly once.
    unique_ids = [i for i in ids if i.startswith("u-")]
    assert len(unique_ids) == len(set(unique_ids)) == len(THEME_QUERIES)


def test_filters_propagate_to_pipeline():
    pipeline = MagicMock()
    pipeline.search.return_value = []
    selector = ThemeSelector(pipeline)

    selector.select(ticker="TSLA", fiscal_year=2023, top_k_per_theme=5)

    for call in pipeline.search.call_args_list:
        kwargs = call.kwargs
        assert kwargs["ticker"] == "TSLA"
        assert kwargs["fiscal_year"] == 2023
        assert kwargs["top_k"] == 5


def test_returns_empty_when_no_themes_match():
    pipeline = MagicMock()
    pipeline.search.return_value = []
    selector = ThemeSelector(pipeline)
    assert selector.select(ticker="X", fiscal_year=2024) == []
