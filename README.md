# ReN SEC Intelligence Engine

> Local-first, $0 autonomous agent system that ingests SEC 10-K filings,
> extracts and structures Item 1A: Risk Factors, and produces a longitudinal
> "Risk Evolution" analysis — every claim grounded in verbatim filing text.

Five tickers (AAPL, TSLA, NVDA, AMZN, MSFT), three fiscal years each,
running entirely on a laptop against a locally-served Llama 3.1 8B.

---

## Quick start

```bash
git clone https://github.com/ahsan-a11y/ren-sec-intelligence.git
cd ren-sec-intelligence
docker compose up --build
```

First run pulls the model (~5 GB) and downloads the embedding/reranker
weights (~400 MB). Subsequent runs are instant.

Then open:

- **http://localhost:8501** — Streamlit UI (pick a ticker, watch the
  agents work, read the evolution narrative)
- **http://localhost:8000/docs** — FastAPI Swagger UI for direct API access

> **Local Python development without Docker:**
> ```bash
> uv venv && uv pip install -e .
> ollama serve & ollama pull llama3.1:8b-instruct-q4_K_M
> uv run uvicorn ren_sec.api.main:app --reload &
> uv run streamlit run src/ren_sec/ui/streamlit_app.py
> ```

---

## Agentic state machine

```mermaid
stateDiagram-v2
    [*] --> Pending
    Pending --> Fetching: orchestrator.run(ticker)
    Fetching --> Extracting: 10-K HTML cached
    Extracting --> Indexing: clean Item 1A text
    Indexing --> Selecting: chunks upserted to Chroma
    Selecting --> Structuring: ~26 themed chunks chosen
    Structuring --> Auditing: list[Risk] proposed
    Auditing --> Structuring: rejected (retry, max 2)
    Auditing --> Analyzing: all source_spans grounded
    Analyzing --> Done: EvolutionReports produced
    Auditing --> Error: max retries exceeded
    Fetching --> Error
    Extracting --> Error
    state Auditing {
        [*] --> verify_each_span
        verify_each_span --> accept: 100% grounded
        verify_each_span --> reject: any span fails fuzzy match
    }
```

The FSM lives in `src/ren_sec/agents/orchestrator.py` and is **deliberately
not built on LangGraph or LangChain** — control flow is the thing reviewers
need to *see*, not the thing a framework hides for them.

### What each agent does

| State | Agent | What it does | Why it's separate |
|---|---|---|---|
| **Structuring** | `Structurer` | Per chunk: prompts the LLM with closed-enum categories and required `source_span`, returns `list[Risk]`. Aggregates and dedups across chunks. | Local LLM context can't fit a full 70k-char Item 1A. |
| **Auditing** | `Auditor` | For every Risk's `source_span`: normalizes whitespace + smart quotes, then `rapidfuzz.partial_ratio ≥ 90` against the source. Rejects ungrounded claims. | Anti-hallucination harness. **Never rewrites — only judges.** |
| **Analyzing** | `Analyst` | **Deterministic diff first**: embed all current + prior risks, cosine match ≥ 0.85 → matched (`reworded` if text differs, `unchanged` if identical). LLM writes the narrative *given* the diff. | Structural claims ("3 added, 1 removed") must be math, not generation. |

### The Auditor loop is the differentiator

Without it, this is a fancy summarizer. With it, every risk on the UI is
traceable to an exact quote — the Auditor runs `rapidfuzz.partial_ratio`
against the original Item 1A text and hands back a verdict listing any
`risk_id`s that failed grounding. The orchestrator then either retries
the Structurer (max 2 attempts) or ships the grounded subset.

In the live AAPL FY2025 benchmark, 70/70 risks passed source grounding
on the first try.

### Retrieval-first selection (the perf unlock)

Naively passing every chunk through the LLM took ~50 minutes per filing —
unusable for a demo. The `ThemeSelector` runs one retrieval query per
`RiskCategory` enum value, takes the top-3 cross-encoder-reranked chunks,
unions them by `chunk_id`, and feeds *that* (~26 chunks instead of 100)
to the Structurer. Same coverage at ~1/4 the LLM cost.

```python
THEME_QUERIES = {
    RiskCategory.CYBERSECURITY: "cybersecurity attacks, data breaches, ransomware…",
    RiskCategory.SUPPLY_CHAIN: "supply chain disruption, component shortages…",
    # … one per closed-enum category
}
```

**Live benchmark on AAPL FY2025:**

| Stage | Wall clock | Output |
|---|---|---|
| Indexing 100 chunks | ~5 s | Chroma persist |
| Theme selection (10 themes × top-3) | 14.8 s | 26 unique chunks |
| Structuring | 441.8 s (~17 s/chunk) | 70 risks across all 10 categories |
| Auditing | 0.02 s | **0/70 rejected** |
| **Total post-index** | **~7.6 min/filing** | |

**Full two-year eval on NVDA (data/evals/nvda_eval.json, captured run in data/evals/nvda_run.txt):**

| | FY2026 | FY2025 |
|---|---|---|
| Grounded risks | **125** | **102** |
| Audit verdict | ACCEPT (125/125) | ACCEPT (102/102) |
| Audit retries | **0** | **0** |
| Top categories | financial 29, operational 22, supply_chain 22 | supply_chain 20, operational 15, financial 15 |

Evolution FY2026 vs FY2025: **60 added · 37 removed · 57 reworded · 8 unchanged**.

> *"NVIDIA's risk disclosure has expanded significantly, with the addition
> of 60 new risks primarily related to operational and geopolitical
> factors. These include business disruptions from various sources,
> cybersecurity threats, and supply chain constraints. The company has
> also reworded 57 existing risks, often simplifying or clarifying their
> language, while removing 37 risks that were previously disclosed."*

The run also exercised both defensive paths: one malformed draft (`title='Terrorism'`, source_span 9 chars) was logged + dropped without halting the batch, and one LLM-invented category (`reputation`, not in the closed enum) was rejected by Pydantic and corrected on the repair retry. Total wall clock: 23.6 minutes for both fiscal years cold-cache.

---

## SEC data "noise" strategy

10-K filings are 1.5 MB of iXBRL-tagged HTML containing 30–80 pages of
legalese: TOC entries that *look* like Item 1A, cross-references in the
cautionary statement, page-footer artifacts, and a "forward-looking
statements" preamble that everyone copy-pastes. The extractor lives in
`src/ren_sec/ingest/extractor.py` and applies the following passes in
order:

### 1. Strip iXBRL tags (preserve text)
Inline-XBRL elements like `<ix:nonNumeric>` wrap real text. We `.unwrap()`
every namespaced element so the values survive but the markup vanishes.

### 2. Locate Item 1A — anchor first, regex fallback
- **Anchor path**: search for `id="item1a"` / `name="item1a"` and walk
  forward until the next Item heading. Apple-style filings rarely use
  these; older filings often do.
- **Regex fallback** is the interesting part:
  - **Strict heading regex**: `Item 1A.?` followed by `Risk Factors`
    within 15 whitespace characters. This single constraint defeats the
    cross-reference problem (`"…Item 1A of this Form 10-K under the
    heading 'Risk Factors'…"` has too much text between, doesn't match).
  - **Bracketed-boundary algorithm**: every Item 1B/2 occurrence partitions
    the document; in each bracket take the *earliest* Item 1A. The
    bracket whose `(start, end)` span is largest is the real section.
    This handles AAPL's 5 Item 1A occurrences (TOC + heading + 3 cross-refs)
    and 4 Item 1B occurrences (TOC pair + real section + cross-ref).

### 3. Strip boilerplate
- Forward-looking-statements paragraphs (regex catches the cautionary
  preamble pattern)
- "Other risks not currently known to us…" closer
- Page-number artifacts and table-of-contents fragments

### 4. Validate
A real Item 1A is dense — sections under 2000 cleaned characters are
almost certainly extraction failures. Caller-overridable threshold for
older or shorter filings.

**Validated on**: AAPL FY2025 (68k cleaned chars), TSLA FY2025 (83k),
both extracting the actual section content and excluding Item 1, Item 1B,
and surrounding noise.

---

## Repo layout

```
src/ren_sec/
├── config.py                 # pydantic-settings; modules import settings
├── ingest/
│   ├── edgar.py              # EDGAR REST client + 6.5 req/s rate limit
│   ├── extractor.py          # Item 1A locator + noise filter (above)
│   └── chunker.py            # paragraph-aware chunking with stable ids
├── retrieval/
│   ├── embeddings.py         # bge-small-en-v1.5 (asymmetric query prefix)
│   ├── store.py              # Chroma persistent client + metadata filters
│   ├── reranker.py           # bge-reranker-base cross-encoder
│   ├── pipeline.py           # search() = pre-filter -> top-N -> rerank -> top-K
│   └── selector.py           # ThemeSelector — retrieval-first chunk picking
├── agents/
│   ├── schemas.py            # closed enums + mandatory source_span
│   ├── llm.py                # Ollama JSON-mode + Pydantic + repair retry
│   ├── structurer.py         # raw chunks -> list[Risk]
│   ├── auditor.py            # source-grounding verifier
│   ├── analyst.py            # deterministic diff + LLM narrative
│   └── orchestrator.py       # explicit FSM (no LangGraph)
├── api/
│   ├── main.py               # FastAPI app factory
│   ├── routes.py             # /jobs/{ticker} + SSE
│   └── jobs.py               # in-memory registry; threadpool runner
└── ui/
    └── streamlit_app.py      # one-file UI; HTTP polling
```

---

## Tech choices and why

| Choice | Why this, not the obvious alternative |
|---|---|
| **Llama 3.1 8B Q4_K_M via Ollama** | Fits in 6 GB RAM; JSON-mode support is what makes the agent layer reliable. Mistral 7B was a close second; chose Llama for the slightly stronger instruction following. |
| **bge-small-en-v1.5 embeddings** | 384 dim, ~130 MB, strong on financial-style English. Asymmetric query prefix lifts retrieval quality on short-query → long-passage workloads. |
| **bge-reranker-base cross-encoder** | Cheap to keep resident alongside the LLM; the score gap between top-3 and top-10 candidates is decisive for `ThemeSelector`. |
| **ChromaDB persistent client (embedded mode)** | Server mode is overkill for a single-laptop demo; embedded gives transactional `where`-filter pre-filtering for free. |
| **No LangChain / LangGraph** | Control flow is what reviewers need to *see*. A 200-line explicit FSM is greppable; a graph framework would obscure the audit-retry edge that's the whole point of the architecture. |
| **No Celery / Redis** | A single FastAPI worker with `asyncio.to_thread` is sufficient at this scale. The orchestrator is sync (Ollama, sentence-transformers, ChromaDB are all sync APIs); offloading to a thread keeps the event loop responsive without the operational cost of a broker. |
| **Streamlit, not React** | Maximizes time on AI; loses ~5% of UI polish vs. React. Worth the trade for a take-home. |

---

## Tests

```bash
.venv/bin/python -m pytest tests/ -v
# 74 passed
```

What the tests cover:

| File | Lines | Verifies |
|---|---|---|
| `test_edgar.py` | 6 | CIK lookup, submissions parsing, primary-doc cache, User-Agent header, 10-K filtering |
| `test_extractor.py` | 8 | iXBRL stripping, anchor + regex paths, Item 1B termination, boilerplate removal, min-length validation |
| `test_chunker.py` | 6 | Paragraph preservation, size targeting, oversized-paragraph splitting, offset tracking, stable id generation |
| `test_store.py` | 6 | Metadata-filter isolation by ticker / fiscal_year, idempotent upsert, top-K cap, reset semantics |
| `test_reranker.py` | 3 | Cross-encoder reordering, top-K cap, empty-input safety |
| `test_selector.py` | 5 | Theme coverage (closed-enum drift detector), id-based dedup across themes, filter propagation |
| `test_schemas.py` | 7 | Closed `RiskCategory` enum, mandatory `source_span`, JobState defaults |
| `test_llm.py` | 4 | First-try success, repair retry, two-failure raise, schema-hint injection |
| `test_structurer.py` | 3 | Cross-chunk aggregation, near-duplicate dedup, empty-chunk handling |
| `test_auditor.py` | 7 | Verbatim accept, smart-quote normalization, fuzzy threshold tuning, partial-batch reject |
| `test_analyst.py` | 5 | Added / removed / reworded / unchanged classification, mocked-narrative path |
| `test_orchestrator.py` | 6 | Full FSM transition order, audit retry loop, max-retry grounded subset, error path, evolution pairing |
| `test_api.py` | 8 | Health/tickers, year validation, full lifecycle, error path, SSE event stream, late subscriber |

No real EDGAR, Ollama, or Chroma activity in unit tests — every external
boundary has a fake or `httpx.MockTransport`.

---

## Smoke and benchmark scripts

| Script | Purpose |
|---|---|
| `scripts/smoke_fetch.py AAPL` | Fetches and extracts Item 1A from real EDGAR; prints stats and previews |
| `scripts/smoke_index.py AAPL` | Full ingest → index → query pipeline against real bge models |
| `scripts/smoke_llm.py` | Verifies `OllamaJSONClient` + `Structurer` against a live Ollama daemon |
| `scripts/bench_retrieval_first.py AAPL` | Times the retrieval-first orchestrator path |

Each script can run independently — useful when bisecting which layer a
behavior change came from.

---

## Design notes for reviewers

A couple of decisions are worth surfacing because they diverge slightly
from a literal reading of the brief — both deliberately, in the direction
of stronger guarantees.

### Auditor placement: between Structurer and Analyst, not after

The brief asks for "a dedicated agent that validates the Analyst's claims
against the source text to prevent hallucinations." We placed the Auditor
**one step earlier**, between the Structurer and the Analyst:

```
Structurer → Auditor → (retry if rejected) → Analyst
```

The reason: every `Risk` object the Analyst diffs is already source-grounded
when it arrives, so a hallucinated span cannot propagate into the diff.
The Analyst's deterministic diff is then pure Python (embeddings + cosine,
no generation), and only the natural-language narrative is unaudited —
constrained by a structure that is itself audited.

Auditing after the Analyst would catch hallucinations *post-fact*, but
allow them to influence the comparison structure first. Earlier auditing
prevents that contamination.

If a literal reading is needed, the natural extension is a second Auditor
pass over the narrative text against the deterministic diff structure
(verifying every risk title quoted in the narrative appears in the diff).
~30 lines, fast follow.

### Filing-type metadata

The brief mentions filtering by `FilingType`. Our scope is 10-Ks only, so
this would normally be implicit. Even so, every chunk now carries a
`filing_type="10-K"` field and the retrieval pipeline supports it as a
filter — so adding 10-Q or 8-K ingestion later is purely an ingest-side
change with no retrieval refactor.

### No LangChain / LangGraph

The orchestrator is a 200-line explicit FSM in `agents/orchestrator.py`.
A graph framework would hide the audit-retry edge that's the whole point
of the architecture. Greppable control flow is a feature, not a missing
abstraction.

---

## Limitations and known trade-offs

- **Risk dedup is loose.** The `Structurer`'s token-set title comparison
  catches near-identical phrasings but misses semantically equivalent
  risks worded very differently (e.g. "Cybersecurity incidents and data
  breaches" vs. "Data Breach and Business Disruption"). An embedding-based
  semantic dedup pass would tighten this — fast follow-up.
- **Job state is in-memory.** `JobRegistry` is a `dict[str, JobState]`.
  Restarting the API drops in-flight jobs. A persistent store (Redis or
  SQLite) would survive restarts; we elected not to introduce that cost
  before there's a multi-worker deployment to justify it.
- **Single Ollama serial path.** The 8B model serializes generations.
  At ~17 s per chunk and ~26 chunks per filing, a 3-year run takes
  ~25 minutes. Acceptable for a demo; would batch-prompt or parallelize
  across multiple Ollama instances for production.
- **Heuristic noise filter.** The extractor handles every filing in our
  five-ticker scope but is regex-based and could miss novel boilerplate
  patterns in unusual filings (older 10-Ks, foreign filers). A learned
  classifier on a corpus of correctly-extracted sections would be a
  natural upgrade.
