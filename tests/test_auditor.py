"""Tests for the Auditor — source-grounding verification."""

from __future__ import annotations

from ren_sec.agents.auditor import Auditor
from ren_sec.agents.schemas import Risk, RiskCategory


SOURCE_TEXT = """Item 1A. Risk Factors

We depend on a limited number of manufacturing partners located primarily in
Asia. Disruption at any of these facilities, whether due to natural disaster,
labor disputes or geopolitical tension, could materially impair our ability
to deliver products to customers.

Cyber-attacks targeting our information systems could compromise sensitive
customer data and damage our reputation. We invest in security controls but
remain exposed to evolving threats."""


def _risk(span: str, *, rid: str = "r1") -> Risk:
    return Risk(
        risk_id=rid,
        category=RiskCategory.CYBERSECURITY,
        title="Some risk title here",
        description="Some risk description that is long enough.",
        source_span=span,
    )


def test_accepts_when_span_matches_verbatim():
    risk = _risk("disruption at any of these facilities")
    verdict = Auditor().audit_risks([risk], SOURCE_TEXT)
    assert verdict.accepted
    assert verdict.rejected_claim_ids == []


def test_accepts_when_span_matches_with_curly_quote_normalization():
    # Source has curly quotes; span uses straight quotes — should still match.
    source = SOURCE_TEXT.replace("evolving threats", "“evolving threats and adversaries”")
    risk = _risk('"evolving threats and adversaries"')
    verdict = Auditor().audit_risks([risk], source)
    assert verdict.accepted, verdict.reason


def test_accepts_when_span_matches_modulo_whitespace():
    risk = _risk("manufacturing\n\npartners  located primarily in Asia")
    verdict = Auditor().audit_risks([risk], SOURCE_TEXT)
    assert verdict.accepted, verdict.reason


def test_rejects_when_span_is_hallucinated():
    risk = _risk("we have completely abandoned the Asian manufacturing strategy")
    verdict = Auditor().audit_risks([risk], SOURCE_TEXT)
    assert not verdict.accepted
    assert risk.risk_id in verdict.rejected_claim_ids


def test_partial_rejection_still_fails_batch():
    good = _risk("cyber-attacks targeting our information systems", rid="good")
    bad = _risk("we plan to acquire three new fabs by Q3", rid="bad")
    verdict = Auditor().audit_risks([good, bad], SOURCE_TEXT)
    assert not verdict.accepted
    assert verdict.rejected_claim_ids == ["bad"]


def test_empty_risk_list_is_trivially_accepted():
    verdict = Auditor().audit_risks([], SOURCE_TEXT)
    assert verdict.accepted
    assert "No risks to audit" in verdict.reason


def test_threshold_is_configurable():
    risk = _risk("Some completely fabricated nonsense that has no support")
    permissive = Auditor(fuzzy_threshold=10).audit_risks([risk], SOURCE_TEXT)
    strict = Auditor(fuzzy_threshold=99).audit_risks([risk], SOURCE_TEXT)
    assert permissive.accepted
    assert not strict.accepted
