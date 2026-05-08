"""Hybrid retrieval pipeline.

Wires the three retrieval components into a single search() entrypoint:

    query + filters
        |
        v
    metadata pre-filter   (Chroma where clause — hard filter)
        |
        v
    top-N semantic        (bge-small bi-encoder)
        |
        v
    cross-encoder rerank  (bge-reranker-base)
        |
        v
    top-K to caller

The pipeline holds long-lived store/embedder/reranker instances so model
loads and Chroma clients amortize across calls.
"""

from __future__ import annotations

from ren_sec.retrieval.reranker import Reranker
from ren_sec.retrieval.store import RetrievedChunk, VectorStore


class RetrievalPipeline:
    def __init__(
        self,
        store: VectorStore | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self._store = store or VectorStore()
        self._reranker = reranker or Reranker()

    @property
    def store(self) -> VectorStore:
        return self._store

    def search(
        self,
        query: str,
        *,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        filing_type: str | None = None,
        section: str | None = None,
        candidate_k: int = 20,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve and re-rank, returning the top_k most relevant chunks."""
        candidates = self._store.query(
            query,
            ticker=ticker,
            fiscal_year=fiscal_year,
            filing_type=filing_type,
            section=section,
            top_k=candidate_k,
        )
        if not candidates:
            return []
        return self._reranker.rerank(query, candidates, top_k=top_k)
