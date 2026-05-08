"""Paragraph-aware chunking for Risk Factor sections.

Risk paragraphs in 10-Ks have semantic integrity — each is typically a self-
contained narrative about a single risk. Fixed-size splitting destroys that.
We split on paragraph boundaries, merge small adjacent paragraphs up to a
character target, and never break a paragraph in the middle.

Each chunk carries the char offsets of its source span so downstream agents
(specifically the Auditor) can verify claims against verbatim text.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

# Target chunk size in characters. Roughly 200 tokens — comfortable for a
# 384-dim embedding and small enough that 5 chunks fit in a 7B-model context
# alongside instructions.
_TARGET_CHARS = 800
# Hard ceiling: a single paragraph longer than this is split at sentence-ish
# boundaries so the embedding can still represent it usefully.
_MAX_CHARS = 1_600
# Below this, a chunk is suspect — likely a stray fragment.
_MIN_CHARS = 80


class Chunk(BaseModel):
    """A retrievable unit of risk text with traceable source coordinates."""

    chunk_id: str = Field(description="Stable hash-based id; safe for upsert keys")
    ticker: str
    accession_number: str
    fiscal_year: int
    filing_type: str = Field(default="10-K", description="SEC form type, e.g. '10-K'")
    section: str = Field(default="1A", description="Section within the filing, e.g. '1A'")
    char_start: int
    char_end: int
    text: str

    @property
    def char_len(self) -> int:
        return self.char_end - self.char_start


@dataclass(slots=True)
class _Paragraph:
    text: str
    start: int
    end: int


def chunk_section(
    text: str,
    *,
    ticker: str,
    accession_number: str,
    fiscal_year: int,
    filing_type: str = "10-K",
    section: str = "1A",
) -> list[Chunk]:
    """Split a cleaned section into traceable chunks.

    Args:
        text: cleaned section body (e.g. output of `extract_item_1a().text`).
        ticker, accession_number, fiscal_year, filing_type, section: metadata
            stamped on every chunk so the store can filter by them.
    """
    paragraphs = _split_paragraphs(text)
    grouped = _group_paragraphs(paragraphs)

    chunks: list[Chunk] = []
    for piece in grouped:
        chunk_text = piece.text.strip()
        if len(chunk_text) < _MIN_CHARS:
            continue
        chunks.append(
            Chunk(
                chunk_id=_chunk_id(accession_number, piece.start, piece.end),
                ticker=ticker,
                accession_number=accession_number,
                fiscal_year=fiscal_year,
                filing_type=filing_type,
                section=section,
                char_start=piece.start,
                char_end=piece.end,
                text=chunk_text,
            )
        )
    return chunks


def _split_paragraphs(text: str) -> list[_Paragraph]:
    """Split on blank-line boundaries, preserving offsets in the source string."""
    out: list[_Paragraph] = []
    pos = 0
    # Use a regex split that captures the separators so we can track offsets.
    for piece in re.split(r"(\n\s*\n)", text):
        if not piece:
            continue
        if piece.strip() == "":
            pos += len(piece)
            continue
        # Trim leading/trailing whitespace but record the unstripped span so
        # offsets line up with the source text.
        start = pos
        end = pos + len(piece)
        out.append(_Paragraph(text=piece.strip(), start=start, end=end))
        pos = end
    return out


def _group_paragraphs(paragraphs: list[_Paragraph]) -> list[_Paragraph]:
    """Merge adjacent small paragraphs to approach _TARGET_CHARS per chunk.

    A paragraph longer than _MAX_CHARS is also subdivided on sentence-ish
    boundaries so the resulting chunks stay embeddable.
    """
    grouped: list[_Paragraph] = []
    buffer: list[_Paragraph] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buffer, buf_len
        if not buffer:
            return
        merged_text = "\n\n".join(p.text for p in buffer)
        grouped.append(_Paragraph(text=merged_text, start=buffer[0].start, end=buffer[-1].end))
        buffer = []
        buf_len = 0

    for para in paragraphs:
        if len(para.text) > _MAX_CHARS:
            flush()
            grouped.extend(_split_long_paragraph(para))
            continue

        if buf_len + len(para.text) > _TARGET_CHARS and buffer:
            flush()

        buffer.append(para)
        buf_len += len(para.text)

    flush()
    return grouped


def _split_long_paragraph(para: _Paragraph) -> list[_Paragraph]:
    """Split a single oversized paragraph at sentence boundaries.

    We avoid breaking mid-sentence because partial sentences embed badly.
    """
    sentence_boundary = re.compile(r"(?<=[\.\?!])\s+(?=[A-Z(])")
    sentences = sentence_boundary.split(para.text)

    pieces: list[_Paragraph] = []
    cursor = para.start
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len, cursor
        if not buf:
            return
        chunk = " ".join(buf).strip()
        pieces.append(_Paragraph(text=chunk, start=cursor, end=cursor + len(chunk)))
        cursor += len(chunk) + 1  # +1 for the space we joined on
        buf = []
        buf_len = 0

    for sent in sentences:
        if buf_len + len(sent) > _TARGET_CHARS and buf:
            flush()
        buf.append(sent)
        buf_len += len(sent) + 1

    flush()
    return pieces


def _chunk_id(accession_number: str, start: int, end: int) -> str:
    """Stable id derived from filing + offsets — re-running indexing is idempotent."""
    h = hashlib.sha1(f"{accession_number}:{start}:{end}".encode()).hexdigest()[:16]
    return f"{accession_number}-{h}"
