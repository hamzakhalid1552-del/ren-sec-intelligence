"""Unit tests for the Chroma-backed VectorStore.

The store talks to a real (in-tmpdir) Chroma instance — Chroma is fast
enough to run in unit tests. We replace the embedder with a deterministic
fake so we don't need to download ~130 MB of model weights to test
metadata-filter semantics.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from ren_sec.ingest.chunker import Chunk
from ren_sec.retrieval.store import VectorStore


class FakeEmbedder:
    """Deterministic 32-dim hash embedder. No semantics — uniqueness only."""

    dimension = 32

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([_hash_vec(t) for t in texts])

    def encode_query(self, text: str) -> np.ndarray:
        return _hash_vec(text)


def _hash_vec(text: str) -> np.ndarray:
    digest = hashlib.sha256(text.encode()).digest()
    # Take 32 bytes -> 32 floats in [0, 1), then L2-normalize.
    raw = np.frombuffer(digest[:32], dtype=np.uint8).astype(np.float32) / 255.0
    norm = np.linalg.norm(raw) or 1.0
    return raw / norm


def _make_chunk(
    *, ticker: str, fiscal_year: int, accession: str, text: str, idx: int = 0
) -> Chunk:
    return Chunk(
        chunk_id=f"{accession}-{idx}",
        ticker=ticker,
        accession_number=accession,
        fiscal_year=fiscal_year,
        section="1A",
        char_start=idx * 1000,
        char_end=idx * 1000 + len(text),
        text=text,
    )


@pytest.fixture
def store(tmp_path):
    s = VectorStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    yield s


def test_upsert_count_matches(store):
    chunks = [
        _make_chunk(
            ticker="AAPL", fiscal_year=2024, accession="acc-1",
            text="cybersecurity risk paragraph", idx=0,
        ),
        _make_chunk(
            ticker="AAPL", fiscal_year=2024, accession="acc-1",
            text="supply chain risk paragraph", idx=1,
        ),
    ]
    n = store.upsert(chunks)
    assert n == 2
    assert store.count() == 2


def test_upsert_is_idempotent_on_chunk_id(store):
    c = _make_chunk(
        ticker="X", fiscal_year=2024, accession="acc-x", text="hello", idx=0
    )
    store.upsert([c])
    store.upsert([c])
    assert store.count() == 1


def test_metadata_filter_isolates_ticker(store):
    store.upsert([
        _make_chunk(
            ticker="AAPL", fiscal_year=2024, accession="acc-a",
            text="apple risk one", idx=0,
        ),
        _make_chunk(
            ticker="TSLA", fiscal_year=2024, accession="acc-t",
            text="tesla risk one", idx=0,
        ),
    ])

    results = store.query("risk", ticker="AAPL", top_k=10)
    assert results
    assert all(r.chunk.ticker == "AAPL" for r in results)


def test_metadata_filter_isolates_fiscal_year(store):
    store.upsert([
        _make_chunk(
            ticker="AAPL", fiscal_year=2023, accession="acc-23",
            text="risk in 2023", idx=0,
        ),
        _make_chunk(
            ticker="AAPL", fiscal_year=2024, accession="acc-24",
            text="risk in 2024", idx=0,
        ),
    ])
    results = store.query("risk", ticker="AAPL", fiscal_year=2024, top_k=10)
    assert results
    assert all(r.chunk.fiscal_year == 2024 for r in results)


def test_metadata_filter_isolates_filing_type(store):
    base = dict(ticker="AAPL", fiscal_year=2024, accession="acc-x", text="some risk text")
    store.upsert([
        _make_chunk(idx=0, **base),
        # Manually swap in a different filing_type by modifying the model post-construct.
    ])
    other = _make_chunk(idx=1, **base)
    other.filing_type = "10-Q"
    store.upsert([other])

    only_10k = store.query("risk", ticker="AAPL", filing_type="10-K", top_k=10)
    assert only_10k
    assert all(r.chunk.filing_type == "10-K" for r in only_10k)


def test_query_returns_at_most_top_k(store):
    chunks = [
        _make_chunk(
            ticker="AAPL", fiscal_year=2024, accession="acc-many",
            text=f"risk number {i}", idx=i,
        )
        for i in range(15)
    ]
    store.upsert(chunks)
    results = store.query("risk", ticker="AAPL", top_k=5)
    assert len(results) == 5


def test_reset_clears_collection(store):
    store.upsert([
        _make_chunk(
            ticker="AAPL", fiscal_year=2024, accession="acc-a",
            text="hello", idx=0,
        ),
    ])
    assert store.count() == 1
    store.reset()
    assert store.count() == 0
