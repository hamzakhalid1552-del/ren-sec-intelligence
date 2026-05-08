"""In-memory job registry with SSE-friendly per-job event queues.

A real production system would persist this in Redis or Postgres. For a
local-first demo, an in-process dict + asyncio queues keep the surface
area small while still supporting:

- Concurrent jobs (each has its own queue)
- Live status streaming (subscribers consume the queue)
- Late subscribers (we replay the latest snapshot before streaming)

The orchestrator is sync code (Ollama, sentence-transformers, ChromaDB are
synchronous APIs). We run it via `asyncio.to_thread` so the FastAPI event
loop never blocks on a 25-minute analysis.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import uuid4

from ren_sec.agents.schemas import JobState

if TYPE_CHECKING:  # pragma: no cover
    from ren_sec.agents.orchestrator import Orchestrator

log = logging.getLogger(__name__)

# Sentinel pushed into a job's queue when the job is finished. SSE handlers
# use this to know when to close the stream.
DONE = object()

OrchestratorFactory = Callable[[], "Orchestrator"]


@dataclass
class _Job:
    state: JobState
    subscribers: list[asyncio.Queue] = field(default_factory=list)
    finished: bool = False


class JobRegistry:
    """Registry + runner for analysis jobs.

    The registry is the single source of truth for live job state. The
    orchestrator's `on_event` callback updates this registry, which then
    fans out to any SSE subscribers.
    """

    def __init__(self, orchestrator_factory: OrchestratorFactory | None = None) -> None:
        self._jobs: dict[str, _Job] = {}
        self._lock = asyncio.Lock()
        # Callable so tests can inject a fake; lazy so we don't pay for
        # model loads at import time.
        self._orchestrator_factory = orchestrator_factory or _default_factory

    # --- public API ---------------------------------------------------------

    async def create(self, ticker: str, *, years_back: int = 3) -> JobState:
        """Register a new job and kick off its background task."""
        ticker = ticker.upper().strip()
        state = JobState(job_id=uuid4().hex[:12], ticker=ticker)
        async with self._lock:
            self._jobs[state.job_id] = _Job(state=state)

        # Schedule but don't await — caller gets the JobState immediately and
        # subscribes to events for progress.
        asyncio.create_task(self._run(state.job_id, years_back))
        return state

    async def get(self, job_id: str) -> JobState | None:
        async with self._lock:
            job = self._jobs.get(job_id)
            return job.state.model_copy(deep=True) if job else None

    async def subscribe(self, job_id: str) -> asyncio.Queue | None:
        """Return a queue that receives a snapshot for every state transition.

        The first item delivered is the current snapshot, so a late subscriber
        does not miss the existing status. Subsequent items are deltas. The
        sentinel `DONE` is delivered when the job finishes (success or error).
        """
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            q: asyncio.Queue = asyncio.Queue()
            await q.put(job.state.model_copy(deep=True))
            if job.finished:
                await q.put(DONE)
            else:
                job.subscribers.append(q)
            return q

    # --- internals ----------------------------------------------------------

    async def _run(self, job_id: str, years_back: int) -> None:
        job = self._jobs[job_id]

        def on_event(state: JobState) -> None:
            # Called from the orchestrator's worker thread. We need to push
            # snapshots back onto the asyncio event loop — `call_soon_threadsafe`
            # is the cheapest correct primitive.
            try:
                loop.call_soon_threadsafe(self._publish, job_id, state.model_copy(deep=True))
            except RuntimeError:  # pragma: no cover - loop already closed
                log.exception("event loop closed while publishing state")

        loop = asyncio.get_running_loop()

        try:
            orch = self._orchestrator_factory()
            await asyncio.to_thread(
                orch.run,
                job.state.ticker,
                years_back=years_back,
                on_event=on_event,
            )
        except Exception as exc:
            log.exception("Job %s crashed", job_id)
            job.state.status = "error"
            job.state.error = f"{type(exc).__name__}: {exc}"
            job.state.touch()
            self._publish(job_id, job.state.model_copy(deep=True))
        finally:
            await self._mark_finished(job_id)

    def _publish(self, job_id: str, snapshot: JobState) -> None:
        """Update the registry's view + fan out to all subscribers."""
        job = self._jobs.get(job_id)
        if job is None:
            return
        job.state = snapshot
        for q in list(job.subscribers):
            try:
                q.put_nowait(snapshot)
            except asyncio.QueueFull:  # pragma: no cover - unbounded queue
                log.warning("subscriber queue full for job %s; dropping event", job_id)

    async def _mark_finished(self, job_id: str) -> None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.finished = True
            for q in job.subscribers:
                await q.put(DONE)
            job.subscribers.clear()


def _default_factory():
    """Create a real Orchestrator. Imported lazily so tests can avoid model loads."""
    from ren_sec.agents.orchestrator import Orchestrator

    return Orchestrator()
