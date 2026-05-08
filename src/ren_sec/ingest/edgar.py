"""SEC EDGAR client.

Fetches company-ticker mappings, submission histories, and primary 10-K
documents, with on-disk caching.

EDGAR rules we obey:
- Every request carries a descriptive User-Agent (settings.sec_user_agent).
- Sustained request rate is capped well below the 10 req/sec advertised limit.
- Filings, once fetched, are written to disk and never re-downloaded.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import date, datetime
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

from ren_sec.config import settings

log = logging.getLogger(__name__)

EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
EDGAR_ARCHIVES_URL = (
    "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_no_dashes}/{primary_doc}"
)

_TICKERS_CACHE_TTL_DAYS = 7
_RATE_LIMIT_INTERVAL = 0.15  # ~6.5 req/s, comfortably under EDGAR's 10/s cap


class _RateLimiter:
    """Thread-safe minimum-interval rate limiter."""

    def __init__(self, interval: float) -> None:
        self._interval = interval
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            sleep_for = self._next_allowed - now
            if sleep_for > 0:
                time.sleep(sleep_for)
                now = time.monotonic()
            self._next_allowed = now + self._interval


class FilingRef(BaseModel):
    """Locator for a single 10-K filing — pure data, no I/O."""

    ticker: str
    cik: int
    accession_number: str = Field(description="With dashes, e.g. 0000320193-24-000123")
    form: str
    filing_date: date
    report_date: date
    primary_document: str
    fiscal_year: int

    @property
    def accession_no_dashes(self) -> str:
        return self.accession_number.replace("-", "")


class EdgarClient:
    """Thin httpx wrapper around the EDGAR REST endpoints we use."""

    def __init__(
        self,
        user_agent: str | None = None,
        cache_dir: Path | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._user_agent = user_agent or settings.sec_user_agent
        self._cache_dir = cache_dir or settings.filings_cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._rate = _RateLimiter(_RATE_LIMIT_INTERVAL)
        self._owns_client = client is None
        self._client = client or httpx.Client(
            headers={"User-Agent": self._user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=httpx.Timeout(30.0),
            follow_redirects=True,
        )

    def __enter__(self) -> EdgarClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    # --- public API ----------------------------------------------------------

    def lookup_cik(self, ticker: str) -> int:
        """Resolve a ticker symbol to its zero-padded CIK integer."""
        mapping = self._load_ticker_map()
        normalized = ticker.upper().strip()
        if normalized not in mapping:
            raise ValueError(f"Ticker {ticker!r} not found in EDGAR company list")
        return mapping[normalized]

    def list_10k_filings(self, ticker: str, limit: int = 3) -> list[FilingRef]:
        """Return the most recent `limit` 10-K filings for `ticker`, newest first."""
        cik = self.lookup_cik(ticker)
        data = self._fetch_submissions(cik)
        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        accessions = recent.get("accessionNumber", [])
        filing_dates = recent.get("filingDate", [])
        report_dates = recent.get("reportDate", [])
        primary_docs = recent.get("primaryDocument", [])

        filings: list[FilingRef] = []
        for form, acc, fdate, rdate, pdoc in zip(
            forms, accessions, filing_dates, report_dates, primary_docs, strict=False
        ):
            if form != "10-K":
                continue
            try:
                report_dt = _parse_date(rdate) if rdate else _parse_date(fdate)
                filing_dt = _parse_date(fdate)
            except ValueError:
                continue
            filings.append(
                FilingRef(
                    ticker=ticker.upper(),
                    cik=cik,
                    accession_number=acc,
                    form=form,
                    filing_date=filing_dt,
                    report_date=report_dt,
                    primary_document=pdoc,
                    fiscal_year=report_dt.year,
                )
            )
            if len(filings) >= limit:
                break

        if not filings:
            raise LookupError(f"No 10-K filings found for {ticker!r}")
        return filings

    def fetch_filing_document(self, filing: FilingRef) -> str:
        """Return the primary 10-K HTML for `filing`, using disk cache when present."""
        cache_path = self.cache_path_for(filing)
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8", errors="replace")

        url = EDGAR_ARCHIVES_URL.format(
            cik=filing.cik,
            accession_no_dashes=filing.accession_no_dashes,
            primary_doc=filing.primary_document,
        )
        log.info("Fetching %s %s from %s", filing.ticker, filing.fiscal_year, url)
        html = self._get_text(url)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(html, encoding="utf-8")
        cache_path.with_suffix(".meta.json").write_text(filing.model_dump_json(indent=2))
        return html

    def cache_path_for(self, filing: FilingRef) -> Path:
        """Where this client persists `filing`'s primary HTML document."""
        return (
            self._cache_dir
            / filing.ticker
            / f"{filing.accession_no_dashes}.html"
        )

    # --- internals -----------------------------------------------------------

    def _load_ticker_map(self) -> dict[str, int]:
        path = self._cache_dir / "_company_tickers.json"
        if path.exists() and _age_days(path) < _TICKERS_CACHE_TTL_DAYS:
            raw = json.loads(path.read_text())
        else:
            raw = json.loads(self._get_text(EDGAR_TICKERS_URL))
            path.write_text(json.dumps(raw))

        # company_tickers.json is keyed by integer-as-string; values have ticker+cik_str.
        out: dict[str, int] = {}
        for entry in raw.values():
            ticker = str(entry["ticker"]).upper()
            out[ticker] = int(entry["cik_str"])
        return out

    def _fetch_submissions(self, cik: int) -> dict:
        url = EDGAR_SUBMISSIONS_URL.format(cik=cik)
        return json.loads(self._get_text(url))

    def _get_text(self, url: str) -> str:
        self._rate.wait()
        resp = self._client.get(url)
        resp.raise_for_status()
        return resp.text


def _parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def _age_days(path: Path) -> float:
    return (time.time() - path.stat().st_mtime) / 86400.0
