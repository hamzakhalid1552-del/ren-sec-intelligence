"""Tests for the FastAPI surface, using a stub orchestrator so no real
LLM, EDGAR, or Chroma activity occurs.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from ren_sec.agents.schemas import (
    AuditVerdict,
    EvolutionReport,
    JobState,
    Risk,
    RiskCategory,
    RiskChange,
)
from ren_sec.api.main import create_app


class _StubOrchestrator:
    """Pretends to be a real Orchestrator but completes in milliseconds."""

    def __init__(self, *, fail: bool = False, emit_count: int = 4) -> None:
        self.fail = fail
        self.emit_count = emit_count

    def run(self, ticker: str, *, years_back: int = 3, on_event: Callable | None = None) -> JobState:
        statuses = [
            "fetching",
            "extracting",
            "indexing",
            "selecting",
            "structuring",
            "auditing",
            "analyzing",
            "done",
        ]
        state = JobState(job_id="stub", ticker=ticker.upper())
        for i, status in enumerate(statuses[: self.emit_count + 1]):
            state.status = status  # type: ignore[assignment]
            state.current_step = f"step {i}"
            state.touch()
            if on_event:
                on_event(state)

        if self.fail:
            raise RuntimeError("simulated failure")

        # Populate mock outputs so the GET /jobs/{id} response is realistic.
        risk = Risk(
            risk_id="r1",
            category=RiskCategory.OPERATIONAL,
            title="Stub risk",
            description="A description that is long enough to validate the schema.",
            source_span="x" * 30,
        )
        state.risks_by_year = {2024: [risk]}
        state.audits_by_year = {2024: AuditVerdict(accepted=True, reason="ok")}
        state.evolution = [
            EvolutionReport(
                ticker=state.ticker,
                current_year=2024,
                prior_year=2023,
                changes=[RiskChange(kind="added", current_risk=risk)],
                narrative="Stub narrative covering the diff between two years.",
            )
        ]
        state.status = "done"
        state.touch()
        if on_event:
            on_event(state)
        return state


def _client(*, fail: bool = False) -> TestClient:
    app = create_app(orchestrator_factory=lambda: _StubOrchestrator(fail=fail))
    return TestClient(app)


def test_health_endpoint():
    with _client() as c:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}


def test_tickers_endpoint_returns_configured_list():
    with _client() as c:
        r = c.get("/tickers")
        assert r.status_code == 200
        body = r.json()
        # Default settings include the five-ticker scope.
        assert "AAPL" in body["tickers"]
        assert "TSLA" in body["tickers"]


def test_post_job_validates_years_back():
    with _client() as c:
        bad = c.post("/jobs/AAPL", params={"years_back": 99})
        assert bad.status_code == 400


def test_get_unknown_job_returns_404():
    with _client() as c:
        r = c.get("/jobs/does-not-exist")
        assert r.status_code == 404


def test_full_job_lifecycle_completes_with_done_status():
    with _client() as c:
        post = c.post("/jobs/AAPL", params={"years_back": 1})
        assert post.status_code == 200
        job_id = post.json()["job_id"]

        # Poll until the stub orchestrator has finished.
        for _ in range(40):
            r = c.get(f"/jobs/{job_id}")
            if r.json()["status"] in {"done", "error"}:
                break
            import time
            time.sleep(0.05)

        final = c.get(f"/jobs/{job_id}").json()
        assert final["status"] == "done"
        assert "2024" in {str(y) for y in final["risks_by_year"].keys()}
        assert final["evolution"][0]["narrative"]


def test_failing_orchestrator_marks_state_error():
    with _client(fail=True) as c:
        post = c.post("/jobs/AAPL", params={"years_back": 1})
        job_id = post.json()["job_id"]

        for _ in range(40):
            r = c.get(f"/jobs/{job_id}")
            if r.json()["status"] in {"done", "error"}:
                break
            import time
            time.sleep(0.05)

        final = c.get(f"/jobs/{job_id}").json()
        assert final["status"] == "error"
        assert "simulated failure" in (final["error"] or "")


def test_sse_stream_emits_state_events_and_done():
    """Verify that the SSE endpoint emits JSON state events and a terminal 'done'."""
    with _client() as c:
        post = c.post("/jobs/AAPL", params={"years_back": 1})
        job_id = post.json()["job_id"]

        events: list[tuple[str, str]] = []
        with c.stream("GET", f"/jobs/{job_id}/events") as resp:
            assert resp.status_code == 200
            current_event: str | None = None
            for line in resp.iter_lines():
                if isinstance(line, bytes):
                    line = line.decode("utf-8")
                if line.startswith("event:"):
                    current_event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data = line.split(":", 1)[1].strip()
                    events.append((current_event or "message", data))
                    if current_event == "done":
                        break

        kinds = [e[0] for e in events]
        assert "state" in kinds
        assert "done" in kinds
        # Every state event payload parses as a JobState dict.
        for kind, payload in events:
            if kind == "state":
                obj = json.loads(payload)
                assert obj["ticker"] == "AAPL"


def test_subscribing_after_completion_yields_snapshot_and_done():
    """A late subscriber should still get the latest state plus 'done'."""
    with _client() as c:
        post = c.post("/jobs/AAPL", params={"years_back": 1})
        job_id = post.json()["job_id"]
        # Wait for completion.
        for _ in range(40):
            if c.get(f"/jobs/{job_id}").json()["status"] in {"done", "error"}:
                break
            import time
            time.sleep(0.05)

        events: list[str] = []
        with c.stream("GET", f"/jobs/{job_id}/events") as resp:
            for line in resp.iter_lines():
                if isinstance(line, bytes):
                    line = line.decode("utf-8")
                if line.startswith("event:"):
                    events.append(line.split(":", 1)[1].strip())
                if events and events[-1] == "done":
                    break

        assert "done" in events
