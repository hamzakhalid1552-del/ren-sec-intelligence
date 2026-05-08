"""ChromaDB-backed vector store with hard metadata filtering.

The "hybrid" in our hybrid retrieval strategy comes from combining hard
metadata pre-filters (ticker / fiscal_year / section) with semantic top-k.
Chroma supports `where` clauses on metadata, so the filter happens before
ANN search rather than as a post-filter.

We feed embeddings in explicitly rather than letting Chroma run its own
embedding function — that keeps the bge query prefix under our control and
makes the index reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ren_sec.config import settings
from ren_sec.ingest.chunker import Chunk
from ren_sec.retrieval.embeddings import Embedder

if TYPE_CHECKING:  # pragma: no cover
    import chromadb

DEFAULT_COLLECTION = "risk_factors"


@dataclass(slots=True)
class RetrievedChunk:
    chunk: Chunk
    score: float  # cosine similarity in [0, 1] when using normalized embeddings


class VectorStore:
    """Thin wrapper around a Chroma persistent collection."""

    def __init__(
        self,
        persist_dir: Path | None = None,
        collection_name: str = DEFAULT_COLLECTION,
        embedder: Embedder | None = None,
    ) -> None:
        self._persist_dir = persist_dir or settings.chroma_persist_dir
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._collection_name = collection_name
        self._embedder = embedder or Embedder()
        self._client: chromadb.api.ClientAPI | None = None
        self._collection = None

    # --- lazy init ----------------------------------------------------------

    def _ensure(self) -> None:
        if self._collection is not None:
            return
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self._client = chromadb.PersistentClient(
            path=str(self._persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # --- write --------------------------------------------------------------

    def upsert(self, chunks: list[Chunk]) -> int:
        """Insert or update chunks. Returns count written."""
        if not chunks:
            return 0
        self._ensure()
        embeddings = self._embedder.encode_passages([c.text for c in chunks])
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[_chunk_metadata(c) for c in chunks],
        )
        return len(chunks)

    # --- read ---------------------------------------------------------------

    def query(
        self,
        text: str,
        *,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        filing_type: str | None = None,
        section: str | None = None,
        top_k: int = 20,
    ) -> list[RetrievedChunk]:
        """Semantic search with hard metadata pre-filtering.

        Returns up to `top_k` chunks ordered by similarity descending.
        """
        self._ensure()
        where = _build_where(
            ticker=ticker,
            fiscal_year=fiscal_year,
            filing_type=filing_type,
            section=section,
        )
        query_emb = self._embedder.encode_query(text)
        result = self._collection.query(
            query_embeddings=[query_emb.tolist()],
            n_results=top_k,
            where=where or None,
        )
        return _materialize_results(result)

    def count(self) -> int:
        self._ensure()
        return int(self._collection.count())

    def reset(self) -> None:
        """Drop and recreate the collection — used in tests and re-indexing."""
        self._ensure()
        assert self._client is not None
        self._client.delete_collection(self._collection_name)
        self._collection = None
        self._ensure()


def _chunk_metadata(c: Chunk) -> dict[str, str | int]:
    return {
        "ticker": c.ticker,
        "fiscal_year": int(c.fiscal_year),
        "filing_type": c.filing_type,
        "section": c.section,
        "accession_number": c.accession_number,
        "char_start": int(c.char_start),
        "char_end": int(c.char_end),
    }


def _build_where(
    *,
    ticker: str | None,
    fiscal_year: int | None,
    filing_type: str | None,
    section: str | None,
) -> dict | None:
    """Compose a Chroma `where` clause from optional metadata filters."""
    clauses: list[dict] = []
    if ticker is not None:
        clauses.append({"ticker": ticker})
    if fiscal_year is not None:
        clauses.append({"fiscal_year": int(fiscal_year)})
    if filing_type is not None:
        clauses.append({"filing_type": filing_type})
    if section is not None:
        clauses.append({"section": section})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _materialize_results(result: dict) -> list[RetrievedChunk]:
    """Translate Chroma's column-oriented result dict back into RetrievedChunks."""
    ids = result.get("ids", [[]])[0]
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    out: list[RetrievedChunk] = []
    for cid, doc, meta, dist in zip(ids, docs, metas, distances, strict=False):
        chunk = Chunk(
            chunk_id=cid,
            ticker=meta["ticker"],
            accession_number=meta["accession_number"],
            fiscal_year=int(meta["fiscal_year"]),
            filing_type=meta.get("filing_type", "10-K"),
            section=meta.get("section", "1A"),
            char_start=int(meta.get("char_start", 0)),
            char_end=int(meta.get("char_end", 0)),
            text=doc,
        )
        # Chroma cosine distance is in [0, 2]; convert to similarity in [-1, 1].
        score = 1.0 - float(dist)
        out.append(RetrievedChunk(chunk=chunk, score=score))
    return out
