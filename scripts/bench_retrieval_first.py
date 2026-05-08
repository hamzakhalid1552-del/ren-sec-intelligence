"""Benchmark the retrieval-first pipeline against a real Ollama daemon.

Compares chunk counts and wall-clock time for one fiscal year of one
ticker. Uses the cached AAPL filing already on disk so we skip the EDGAR
network roundtrip.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from ren_sec.agents.auditor import Auditor
from ren_sec.agents.llm import OllamaJSONClient
from ren_sec.agents.structurer import Structurer
from ren_sec.ingest.chunker import chunk_section
from ren_sec.ingest.edgar import EdgarClient
from ren_sec.ingest.extractor import extract_item_1a
from ren_sec.retrieval.pipeline import RetrievalPipeline
from ren_sec.retrieval.selector import ThemeSelector


def main(ticker: str = "AAPL") -> int:
    with EdgarClient() as edgar:
        f = edgar.list_10k_filings(ticker, limit=1)[0]
        html = edgar.fetch_filing_document(f)

    extracted = extract_item_1a(html)
    chunks = chunk_section(
        extracted.text,
        ticker=f.ticker,
        accession_number=f.accession_number,
        fiscal_year=f.fiscal_year,
    )
    print(f"[ingest] {f.ticker} FY{f.fiscal_year}: {len(chunks)} total chunks")

    pipeline = RetrievalPipeline()
    pipeline.store.reset()
    pipeline.store.upsert(chunks)

    selector = ThemeSelector(pipeline)
    t0 = time.perf_counter()
    selected = selector.select(
        ticker=f.ticker, fiscal_year=f.fiscal_year, top_k_per_theme=3
    )
    dt_select = time.perf_counter() - t0
    print(
        f"[select] {len(selected)} unique chunks across {len(selector._themes)} themes "
        f"({dt_select:.1f}s)"
    )

    structurer = Structurer(llm=OllamaJSONClient())
    t0 = time.perf_counter()
    risks = structurer.structure_filing(selected)
    dt_struct = time.perf_counter() - t0
    print(f"[structure] {len(risks)} risks extracted in {dt_struct:.1f}s "
          f"({dt_struct / max(len(selected), 1):.1f}s/chunk)")

    auditor = Auditor()
    t0 = time.perf_counter()
    verdict = auditor.audit_risks(risks, extracted.text)
    dt_audit = time.perf_counter() - t0
    print(
        f"[audit] {'ACCEPT' if verdict.accepted else 'REJECT'} | "
        f"rejected {len(verdict.rejected_claim_ids)}/{len(risks)} | "
        f"{dt_audit:.2f}s"
    )

    print("\n--- categorized risks ---")
    by_cat: dict[str, list[str]] = {}
    for r in risks:
        by_cat.setdefault(r.category.value, []).append(r.title)
    for cat, titles in sorted(by_cat.items()):
        print(f"[{cat}] ({len(titles)})")
        for t in titles:
            print(f"  - {t}")

    print(f"\n[total] {dt_select + dt_struct + dt_audit:.1f}s end-to-end (post-index)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "AAPL"))
