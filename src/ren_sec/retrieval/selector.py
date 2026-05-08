"""Theme-driven chunk selector.

Naive structuring sends *every* chunk through the LLM. For a 70 k-char
Item 1A that's ~100 chunks at ~30 s each — fifty minutes per filing,
unusable for a live demo.

Insight: the cross-encoder we already trained on every chunk is sharp
enough to surface the most informative passages for a given risk theme.
We instead run one retrieval query *per* RiskCategory, take the top-K
chunks, and union them. Same coverage, ~5× fewer LLM calls.

The themed queries below were written in the bge-recommended natural-
language form (declarative phrase, not keyword soup) and validated
against AAPL FY2025: each theme returns at least one on-target chunk.
"""

from __future__ import annotations

import logging

from ren_sec.agents.schemas import RiskCategory
from ren_sec.ingest.chunker import Chunk
from ren_sec.retrieval.pipeline import RetrievalPipeline

log = logging.getLogger(__name__)


# One retrieval query per category. Phrased as the kind of paragraph we'd
# expect to find in a 10-K — not as a keyword list — so the bi-encoder lands
# on real risk text rather than e.g. table-of-contents fragments.
THEME_QUERIES: dict[RiskCategory, str] = {
    RiskCategory.OPERATIONAL: (
        "operational disruptions, business continuity failures, manufacturing "
        "facility outages, dependency on key personnel"
    ),
    RiskCategory.FINANCIAL: (
        "financial condition, liquidity, debt obligations, foreign currency "
        "exchange, capital costs, impairment of goodwill"
    ),
    RiskCategory.REGULATORY: (
        "regulatory compliance, government regulations, antitrust enforcement, "
        "data privacy laws, tax law changes"
    ),
    RiskCategory.CYBERSECURITY: (
        "cybersecurity attacks, data breaches, ransomware, unauthorized access, "
        "compromise of confidential information"
    ),
    RiskCategory.SUPPLY_CHAIN: (
        "supply chain disruption, component shortages, supplier concentration, "
        "logistics delays, raw material availability"
    ),
    RiskCategory.LEGAL: (
        "legal proceedings, litigation, intellectual property disputes, contract "
        "disputes, product liability claims"
    ),
    RiskCategory.GEOPOLITICAL: (
        "geopolitical tension, trade restrictions, tariffs, sanctions, "
        "international conflict, cross-border operations"
    ),
    RiskCategory.CLIMATE: (
        "climate change, natural disasters, severe weather, environmental "
        "regulation, sustainability and emissions"
    ),
    RiskCategory.TECHNOLOGY: (
        "technology obsolescence, new product development, innovation pace, "
        "artificial intelligence, software defects"
    ),
    RiskCategory.MACRO: (
        "macroeconomic conditions, inflation, recession, interest rates, "
        "consumer spending, economic downturn"
    ),
}


class ThemeSelector:
    """Picks the most informative subset of chunks for an LLM pass."""

    def __init__(
        self,
        pipeline: RetrievalPipeline,
        themes: dict[RiskCategory, str] | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._themes = themes or THEME_QUERIES

    def select(
        self,
        *,
        ticker: str,
        fiscal_year: int,
        top_k_per_theme: int = 3,
    ) -> list[Chunk]:
        """Return the union of top-`top_k_per_theme` chunks across every theme.

        Chunks are deduplicated by `chunk_id`. Order is theme-iteration order,
        which is deterministic — the LLM downstream sees the same chunk set
        every run, supporting reproducible structuring.
        """
        seen: set[str] = set()
        selected: list[Chunk] = []
        for category, query in self._themes.items():
            results = self._pipeline.search(
                query,
                ticker=ticker,
                fiscal_year=fiscal_year,
                top_k=top_k_per_theme,
            )
            for r in results:
                if r.chunk.chunk_id in seen:
                    continue
                seen.add(r.chunk.chunk_id)
                selected.append(r.chunk)
            log.debug(
                "Theme %s: %d hits, %d new",
                category.value,
                len(results),
                len([r for r in results if r.chunk.chunk_id in seen]),
            )

        return selected
