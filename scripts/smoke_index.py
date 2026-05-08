"""End-to-end smoke test of the indexing layer.

Takes the AAPL filing already cached on disk, runs the full pipeline, and
prints the top-5 chunks for a handful of representative queries. First run
will download bge-small (~130 MB) and bge-reranker-base (~280 MB).
"""

from __future__ import annotations

import sys
from pathlib import Path
import time

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from ren_sec.ingest.chunker import chunk_section
from ren_sec.ingest.edgar import EdgarClient
from ren_sec.ingest.extractor import extract_item_1a
from ren_sec.retrieval.pipeline import RetrievalPipeline


QUERIES = [
    "supply chain disruption and component shortages",
    "cybersecurity attacks and data breaches",
    "regulatory and legal compliance risks",
]


def main(ticker: str = "AAPL") -> int:
    t0 = time.perf_counter()

    with EdgarClient() as edgar:
        filings = edgar.list_10k_filings(ticker, limit=1)
        f = filings[0]
        html = edgar.fetch_filing_document(f)

    extracted = extract_item_1a(html)
    print(
        f"[ingest] {f.ticker} FY{f.fiscal_year}: "
        f"{extracted.cleaned_chars:,} cleaned chars (method={extracted.method})"
    )

    chunks = chunk_section(
        extracted.text,
        ticker=f.ticker,
        accession_number=f.accession_number,
        fiscal_year=f.fiscal_year,
    )
    print(f"[chunk] {len(chunks)} chunks; sizes: "
          f"min={min(c.char_len for c in chunks)} "
          f"max={max(c.char_len for c in chunks)} "
          f"mean={sum(c.char_len for c in chunks)//len(chunks)}")

    pipeline = RetrievalPipeline()
    # Reset the collection so re-runs of this script start clean.
    pipeline.store.reset()

    written = pipeline.store.upsert(chunks)
    print(f"[index] upserted {written} chunks; collection size = {pipeline.store.count()}")

    for q in QUERIES:
        print(f"\n--- query: {q!r} ---")
        results = pipeline.search(q, ticker=f.ticker, fiscal_year=f.fiscal_year, top_k=3)
        for i, r in enumerate(results, start=1):
            preview = r.chunk.text.replace("\n", " ")[:180]
            print(f"  [{i}] score={r.score:+.3f} chars={r.chunk.char_len}  {preview}...")

    print(f"\n[done] total {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "AAPL"))
