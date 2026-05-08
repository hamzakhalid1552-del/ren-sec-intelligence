"""Cross-encoder re-ranker.

Bi-encoders (the embedding model) are fast but coarse. A cross-encoder reads
the query and candidate together and produces a much sharper relevance
score, at the cost of one model call per (query, candidate) pair. We reserve
it for the top-k after semantic retrieval.

Model: BAAI/bge-reranker-base — small enough to keep resident alongside
Llama 3.1 8B and the embedder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ren_sec.config import settings
from ren_sec.retrieval.store import RetrievedChunk

if TYPE_CHECKING:  # pragma: no cover
    from sentence_transformers import CrossEncoder


class Reranker:
    """Lazy-loaded cross-encoder for relevance re-ranking."""

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or settings.reranker_model
        self._model: CrossEncoder | None = None

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Score each candidate against the query, return the top_k by score."""
        if not candidates:
            return []
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        # Replace the bi-encoder score with the cross-encoder score so callers
        # downstream see a single coherent ranking.
        rescored = [
            RetrievedChunk(chunk=c.chunk, score=float(s))
            for c, s in zip(candidates, scores, strict=False)
        ]
        rescored.sort(key=lambda r: r.score, reverse=True)
        return rescored[:top_k]
