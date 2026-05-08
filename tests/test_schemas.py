"""Tests for the inter-agent schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ren_sec.agents.schemas import (
    AuditVerdict,
    EvolutionReport,
    JobState,
    Risk,
    RiskCategory,
    RiskChange,
)


def _make_risk(**overrides) -> Risk:
    base = dict(
        risk_id="r1",
        category=RiskCategory.CYBERSECURITY,
        title="Cybersecurity attacks could disrupt operations",
        description="Hostile actors could compromise our systems and impair operations.",
        source_span="hostile actors could compromise our systems and impair operations",
    )
    base.update(overrides)
    return Risk(**base)


def test_risk_category_is_closed_enum():
    with pytest.raises(ValidationError):
        Risk(
            risk_id="r1",
            category="made_up_category",  # type: ignore[arg-type]
            title="x" * 4,
            description="x" * 11,
            source_span="x" * 21,
        )


def test_risk_requires_source_span():
    with pytest.raises(ValidationError):
        _make_risk(source_span="too short")  # under min_length


def test_risk_severity_is_optional():
    r = _make_risk(severity_signal=None)
    assert r.severity_signal is None
    r = _make_risk(severity_signal="high")
    assert r.severity_signal == "high"


def test_risk_change_supports_partial_payload():
    # An "added" change has only current_risk; a "removed" only prior_risk.
    added = RiskChange(kind="added", current_risk=_make_risk())
    removed = RiskChange(kind="removed", prior_risk=_make_risk(risk_id="r-old"))
    assert added.prior_risk is None
    assert removed.current_risk is None


def test_evolution_report_requires_narrative():
    r = _make_risk()
    with pytest.raises(ValidationError):
        EvolutionReport(
            ticker="AAPL",
            current_year=2024,
            prior_year=2023,
            changes=[RiskChange(kind="added", current_risk=r)],
            narrative="too short",  # under min_length
        )


def test_audit_verdict_defaults_to_no_rejections():
    v = AuditVerdict(accepted=True)
    assert v.rejected_claim_ids == []
    assert v.reason == ""


def test_job_state_initial_status_is_pending():
    s = JobState(job_id="j1", ticker="AAPL")
    assert s.status == "pending"
    assert s.audit_retries == 0
    assert s.evolution == []
    s.touch()
    assert s.updated_at >= s.created_at
