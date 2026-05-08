"""Unit tests for the paragraph-aware chunker."""

from __future__ import annotations

from ren_sec.ingest.chunker import chunk_section


def _section(*paragraphs: str) -> str:
    return "\n\n".join(paragraphs)


def test_each_chunk_carries_filing_metadata():
    text = _section("First risk paragraph " * 10, "Second risk paragraph " * 10)
    chunks = chunk_section(
        text,
        ticker="AAPL",
        accession_number="0000320193-24-000123",
        fiscal_year=2024,
    )
    assert chunks
    for c in chunks:
        assert c.ticker == "AAPL"
        assert c.accession_number == "0000320193-24-000123"
        assert c.fiscal_year == 2024
        assert c.section == "1A"


def test_small_paragraphs_merge_to_target_size():
    # 8 short paragraphs of ~120 chars each — should merge into ~2 chunks.
    paras = [("Risk paragraph " * 8).strip() for _ in range(8)]
    text = _section(*paras)
    chunks = chunk_section(
        text, ticker="X", accession_number="acc", fiscal_year=2024
    )
    assert 1 < len(chunks) < len(paras), "merging should reduce chunk count"


def test_long_paragraph_is_split_at_sentence_boundaries():
    # One huge paragraph of ~2000 chars across many sentences.
    long_para = " ".join(
        [f"Risk sentence number {i}." for i in range(120)]
    )
    chunks = chunk_section(
        long_para, ticker="X", accession_number="acc", fiscal_year=2024
    )
    assert len(chunks) >= 2
    for c in chunks:
        # No chunk should be wildly oversized.
        assert c.char_len < 1_700


def test_chunk_offsets_stay_within_source():
    text = _section("alpha " * 30, "beta " * 30, "gamma " * 30)
    chunks = chunk_section(
        text, ticker="X", accession_number="acc", fiscal_year=2024
    )
    for c in chunks:
        assert 0 <= c.char_start <= len(text)
        assert c.char_end <= len(text) + 1
        assert c.char_end >= c.char_start


def test_chunk_id_is_stable_and_unique():
    text = _section("alpha " * 30, "beta " * 30, "gamma " * 30)
    a = chunk_section(text, ticker="X", accession_number="acc", fiscal_year=2024)
    b = chunk_section(text, ticker="X", accession_number="acc", fiscal_year=2024)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert len({c.chunk_id for c in a}) == len(a), "ids must be unique within filing"


def test_drops_subminimum_fragments():
    # Only one tiny line — under the _MIN_CHARS floor.
    chunks = chunk_section(
        "tiny", ticker="X", accession_number="acc", fiscal_year=2024
    )
    assert chunks == []
