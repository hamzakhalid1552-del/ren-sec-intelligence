"""Unit tests for the Item 1A extractor."""

from __future__ import annotations

import pytest

from ren_sec.ingest.extractor import ExtractionError, extract_item_1a
from tests.fixtures.sample_10k import (
    NO_ITEM_1A_HTML,
    SAMPLE_10K_HTML,
    TOO_SHORT_ITEM_1A_HTML,
)

# Fixture is intentionally smaller than a real 10-K; lower the threshold so
# the synthetic body still passes the plausibility check.
_TEST_MIN_CHARS = 500


def test_extracts_item_1a_body_from_realistic_filing():
    result = extract_item_1a(SAMPLE_10K_HTML, min_chars=_TEST_MIN_CHARS)
    text = result.text.lower()

    # All four risk subsections present.
    assert "operational risks" in text
    assert "cybersecurity risks" in text
    assert "regulatory risks" in text
    assert "supply chain risks" in text


def test_stops_at_item_1b():
    result = extract_item_1a(SAMPLE_10K_HTML, min_chars=_TEST_MIN_CHARS)
    text = result.text.lower()
    assert "unresolved staff comments" not in text
    assert "principal executive offices" not in text


def test_strips_forward_looking_preamble():
    result = extract_item_1a(SAMPLE_10K_HTML, min_chars=_TEST_MIN_CHARS)
    text = result.text.lower()
    assert "private securities litigation reform" not in text
    assert "forward-looking statements" not in text


def test_strips_other_risks_closer():
    result = extract_item_1a(SAMPLE_10K_HTML, min_chars=_TEST_MIN_CHARS)
    assert "not currently known to us" not in result.text.lower()


def test_strips_ixbrl_tags_but_keeps_text():
    result = extract_item_1a(SAMPLE_10K_HTML, min_chars=_TEST_MIN_CHARS)
    # The text inside <ix:*> tags should survive...
    assert "manufacturing partners" in result.text
    assert "data privacy" in result.text
    # ...while the tags themselves do not appear.
    assert "ix:nonNumeric" not in result.text
    assert "ix:nonFraction" not in result.text
    assert "contextRef" not in result.text


def test_raises_when_section_absent():
    with pytest.raises(ExtractionError):
        extract_item_1a(NO_ITEM_1A_HTML, min_chars=_TEST_MIN_CHARS)


def test_raises_when_section_too_short():
    with pytest.raises(ExtractionError):
        extract_item_1a(TOO_SHORT_ITEM_1A_HTML, min_chars=_TEST_MIN_CHARS)


def test_reports_extraction_method():
    result = extract_item_1a(SAMPLE_10K_HTML, min_chars=_TEST_MIN_CHARS)
    assert result.method in {"anchor", "regex"}
    assert result.cleaned_chars > 0
    assert result.cleaned_chars <= result.source_chars
