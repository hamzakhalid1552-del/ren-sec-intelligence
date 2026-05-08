"""Embedding model wrapper.

Lazy-loaded sentence-transformers wrapper around BAAI/bge-small-en-v1.5.
The bge family uses an asymmetric query prefix — prepending it lifts query
quality noticeably without changing document encoding. Normalized embeddings
mean cosine similarity == dot product, which Chroma's default `cosine`
metric expects.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ren_sec.config import settings

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np
    from sentence_transformers import SentenceTransformer

# Recommended query instruction for bge-* models. No prefix for documents.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    """Encode passages and queries to dense vectors."""

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or settings.embedding_model
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """Encode document/passage texts. Returns L2-normalized vectors."""
        return self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def encode_query(self, text: str) -> np.ndarray:
        """Encode a query with the bge-recommended instruction prefix."""
        return self.model.encode(
            _BGE_QUERY_PREFIX + text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
