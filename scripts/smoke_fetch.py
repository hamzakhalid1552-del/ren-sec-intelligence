"""Smoke-test the ingest layer against real EDGAR.

Fetches the most recent 10-K for AAPL, extracts Item 1A, and prints diagnostic
stats so we can eyeball the result. Costs nothing — just network bandwidth.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python scripts/smoke_fetch.py` from the repo root without an install.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from ren_sec.ingest.edgar import EdgarClient
from ren_sec.ingest.extractor import extract_item_1a


def main(ticker: str = "AAPL") -> int:
    with EdgarClient() as edgar:
        filings = edgar.list_10k_filings(ticker, limit=1)
        f = filings[0]
        print(f"Filing: {f.ticker} FY{f.fiscal_year} | {f.accession_number} | filed {f.filing_date}")

        html = edgar.fetch_filing_document(f)
        print(f"HTML length: {len(html):,} chars")

        result = extract_item_1a(html)
        print(f"Method:        {result.method}")
        print(f"Source span:   {result.source_chars:,} chars")
        print(f"Cleaned span:  {result.cleaned_chars:,} chars")
        print()
        print("--- first 800 chars of extracted Item 1A ---")
        print(result.text[:800])
        print("--- last 400 chars ---")
        print(result.text[-400:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "AAPL"))
