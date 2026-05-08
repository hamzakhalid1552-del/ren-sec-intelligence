"""End-to-end smoke test of the OllamaJSONClient against the real daemon.

Verifies three things matter for Day 4:
1. Ollama is reachable.
2. JSON mode produces valid JSON.
3. Pydantic validation succeeds (or repair succeeds when it doesn't).

Then runs the Structurer over a single chunk from the cached AAPL filing
to confirm the agent layer works against a live LLM, not just mocks.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from pydantic import BaseModel

from ren_sec.agents.llm import OllamaJSONClient
from ren_sec.agents.structurer import Structurer
from ren_sec.ingest.chunker import chunk_section
from ren_sec.ingest.edgar import EdgarClient
from ren_sec.ingest.extractor import extract_item_1a


class _Greeting(BaseModel):
    greeting: str
    word_count: int


def main() -> int:
    llm = OllamaJSONClient()
    print(f"[setup] model={llm.model_name}")

    # 1) Tiny structured generation.
    t0 = time.perf_counter()
    out = llm.generate_json(
        user_prompt="Greet the user briefly and report the word count of your greeting.",
        schema=_Greeting,
    )
    print(f"[json-mode] {out.model_dump()}  ({time.perf_counter() - t0:.1f}s)")

    # 2) Real chunk through the Structurer.
    print("\n[structurer] running over one chunk of AAPL FY2025 Item 1A ...")
    with EdgarClient() as edgar:
        f = edgar.list_10k_filings("AAPL", limit=1)[0]
        html = edgar.fetch_filing_document(f)

    extracted = extract_item_1a(html)
    chunks = chunk_section(
        extracted.text,
        ticker=f.ticker,
        accession_number=f.accession_number,
        fiscal_year=f.fiscal_year,
    )
    # Use a chunk from the middle that's likely to mention concrete risks.
    sample = chunks[len(chunks) // 2]
    print(f"[chunk] {sample.char_len} chars; preview: {sample.text[:160]!r}...")

    structurer = Structurer(llm=llm)
    t0 = time.perf_counter()
    risks = structurer.structure_filing([sample])
    elapsed = time.perf_counter() - t0
    print(f"[structurer] extracted {len(risks)} risks in {elapsed:.1f}s")
    for r in risks:
        print(f"  - [{r.category.value}] {r.title}")
        print(f"    span: {r.source_span[:100]!r}...")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
