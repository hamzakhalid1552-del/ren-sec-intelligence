"""HTTP endpoints for the ReN SEC Intelligence Engine.

Endpoint summary:
- GET  /health                 — liveness probe
- GET  /tickers                — configured ticker list (drives the UI dropdown)
- POST /jobs/{ticker}          — start an analysis job
- GET  /jobs/{job_id}          — current JobState snapshot
- GET  /jobs/{job_id}/events   — SSE stream of JobState deltas
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from sse_starlette.sse import EventSourceResponse

from ren_sec.api.jobs import DONE, JobRegistry
from ren_sec.config import settings

log = logging.getLogger(__name__)

# Heartbeat interval — without this, idle SSE connections can be dropped by
# proxies between us and the browser.
_SSE_HEARTBEAT_S = 15.0


def build_router(registry: JobRegistry) -> APIRouter:
    """Construct the API router bound to a specific JobRegistry instance."""
    router = APIRouter()

    @router.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @router.get("/tickers")
    async def tickers() -> dict[str, list[str]]:
        return {"tickers": list(settings.tickers)}

    @router.post("/jobs/{ticker}")
    async def create_job(ticker: str, years_back: int = 3) -> dict[str, str]:
        if years_back < 1 or years_back > 10:
            raise HTTPException(status_code=400, detail="years_back must be 1..10")
        state = await registry.create(ticker, years_back=years_back)
        return {
            "job_id": state.job_id,
            "ticker": state.ticker,
            "status": state.status,
            "events_url": f"/jobs/{state.job_id}/events",
            "state_url": f"/jobs/{state.job_id}",
        }

    @router.get("/jobs/{job_id}")
    async def get_job(job_id: str) -> dict:
        state = await registry.get(job_id)
        if state is None:
            raise HTTPException(status_code=404, detail="job not found")
        return state.model_dump(mode="json")

    @router.get("/jobs/{job_id}/events")
    async def job_events(job_id: str, request: Request) -> EventSourceResponse:
        queue = await registry.subscribe(job_id)
        if queue is None:
            raise HTTPException(status_code=404, detail="job not found")

        async def stream() -> AsyncIterator[dict[str, str]]:
            while True:
                if await request.is_disconnected():  # client closed the stream
                    return
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=_SSE_HEARTBEAT_S)
                except asyncio.TimeoutError:
                    yield {"event": "heartbeat", "data": ""}
                    continue
                if item is DONE:
                    yield {"event": "done", "data": ""}
                    return
                # `item` is a JobState snapshot.
                yield {
                    "event": "state",
                    "data": json.dumps(item.model_dump(mode="json")),
                }

        return EventSourceResponse(stream())

    return router
