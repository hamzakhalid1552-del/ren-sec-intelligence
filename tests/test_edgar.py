"""Unit tests for the EDGAR client. No real network calls — every test wires
a httpx MockTransport so we can assert request shape and parse responses
deterministically."""

from __future__ import annotations

import json

import httpx
import pytest

from ren_sec.ingest.edgar import EdgarClient
from tests.fixtures.sample_10k import (
    SAMPLE_10K_HTML,
    SAMPLE_SUBMISSIONS_JSON,
    SAMPLE_TICKERS_JSON,
)


def _build_client(tmp_path, handler) -> EdgarClient:
    transport = httpx.MockTransport(handler)
    httpx_client = httpx.Client(
        transport=transport,
        headers={"User-Agent": "test-agent test@example.com"},
        timeout=httpx.Timeout(5.0),
        follow_redirects=True,
    )
    return EdgarClient(
        user_agent="test-agent test@example.com",
        cache_dir=tmp_path,
        client=httpx_client,
    )


def test_lookup_cik_returns_integer(tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        assert "company_tickers.json" in req.url.path
        return httpx.Response(200, json=SAMPLE_TICKERS_JSON)

    with _build_client(tmp_path, handler) as edgar:
        assert edgar.lookup_cik("AAPL") == 320193
        # case-insensitive
        assert edgar.lookup_cik("aapl") == 320193


def test_lookup_cik_unknown_ticker_raises(tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=SAMPLE_TICKERS_JSON)

    with _build_client(tmp_path, handler) as edgar:
        with pytest.raises(ValueError, match="not found"):
            edgar.lookup_cik("ZZZZ")


def test_ticker_map_is_cached_on_disk(tmp_path):
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=SAMPLE_TICKERS_JSON)

    with _build_client(tmp_path, handler) as edgar:
        edgar.lookup_cik("AAPL")
        edgar.lookup_cik("TSLA")

    # Only the first call should have hit the network — the second uses cache.
    assert calls["n"] == 1
    assert (tmp_path / "_company_tickers.json").exists()


def test_list_10k_filings_filters_form_and_limits(tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        if "company_tickers.json" in req.url.path:
            return httpx.Response(200, json=SAMPLE_TICKERS_JSON)
        if "submissions" in req.url.path:
            assert "User-Agent" in req.headers
            return httpx.Response(200, json=SAMPLE_SUBMISSIONS_JSON)
        return httpx.Response(404)

    with _build_client(tmp_path, handler) as edgar:
        filings = edgar.list_10k_filings("AAPL", limit=3)

    assert len(filings) == 3
    assert all(f.form == "10-K" for f in filings)
    # newest first
    assert filings[0].fiscal_year == 2024
    assert filings[1].fiscal_year == 2023
    assert filings[2].fiscal_year == 2022
    assert filings[0].accession_no_dashes == "000032019324000123"


def test_fetch_filing_document_caches_locally(tmp_path):
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if "company_tickers.json" in req.url.path:
            return httpx.Response(200, json=SAMPLE_TICKERS_JSON)
        if "submissions" in req.url.path:
            return httpx.Response(200, json=SAMPLE_SUBMISSIONS_JSON)
        if req.url.path.endswith(".htm"):
            calls["n"] += 1
            return httpx.Response(200, text=SAMPLE_10K_HTML)
        return httpx.Response(404)

    with _build_client(tmp_path, handler) as edgar:
        filings = edgar.list_10k_filings("AAPL", limit=1)
        html_a = edgar.fetch_filing_document(filings[0])
        html_b = edgar.fetch_filing_document(filings[0])

    assert html_a == html_b == SAMPLE_10K_HTML
    assert calls["n"] == 1, "second fetch should come from disk cache"
    cache_path = edgar.cache_path_for(filings[0])
    assert cache_path.exists()
    meta = json.loads(cache_path.with_suffix(".meta.json").read_text())
    assert meta["accession_number"] == "0000320193-24-000123"


def test_user_agent_header_is_sent(tmp_path):
    captured = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured["ua"] = req.headers.get("User-Agent")
        return httpx.Response(200, json=SAMPLE_TICKERS_JSON)

    with _build_client(tmp_path, handler) as edgar:
        edgar.lookup_cik("AAPL")

    assert captured["ua"] == "test-agent test@example.com"
