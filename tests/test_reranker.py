"""Unit tests for the cross-encoder reranker, using a fake CrossEncoder so
we don't need the real model weights in CI.
"""

from __future__ import annotations

from typing import Sequence

from ren_sec.ingest.chunker import Chunk
from ren_sec.retrieval.reranker import Reranker
from ren_sec.retrieval.store import RetrievedChunk


class FakeCrossEncoder:
    """Returns score = number of shared lowercase tokens between query and doc."""

    @staticmethod
    def predict(pairs: Sequence[tuple[str, str]], show_progress_bar: bool = False):
        out = []
        for q, d in pairs:
            qset = set(q.lower().split())
            dset = set(d.lower().split())
            out.append(float(len(qset & dset)))
        return out


def _retrieved(text: str, score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=f"id-{text[:8]}",
            ticker="X",
            accession_number="acc",
            fiscal_year=2024,
            section="1A",
            char_start=0,
            char_end=len(text),
            text=text,
        ),
        score=score,
    )


def test_reranker_reorders_by_cross_encoder_score():
    rr = Reranker()
    rr._model = FakeCrossEncoder()  # type: ignore[assignment]

    candidates = [
        _retrieved("apple supply chain disruption", score=0.9),  # bi-encoder said best
        _retrieved("cybersecurity attack on networks", score=0.8),
        _retrieved("supply chain lithium concentration", score=0.7),
    ]
    out = rr.rerank("supply chain", candidates, top_k=2)

    assert len(out) == 2
    # Cross-encoder picks the two with most shared tokens with "supply chain".
    assert "supply chain" in out[0].chunk.text.lower()
    assert "supply chain" in out[1].chunk.text.lower()


def test_reranker_handles_empty_candidates():
    rr = Reranker()
    rr._model = FakeCrossEncoder()  # type: ignore[assignment]
    assert rr.rerank("anything", [], top_k=5) == []


def test_top_k_caps_results():
    rr = Reranker()
    rr._model = FakeCrossEncoder()  # type: ignore[assignment]
    candidates = [_retrieved(f"alpha beta gamma {i}") for i in range(10)]
    out = rr.rerank("alpha", candidates, top_k=3)
    assert len(out) == 3
