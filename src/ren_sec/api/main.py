"""FastAPI application factory.

Run in dev with:

    uv run uvicorn ren_sec.api.main:app --reload

The factory builds a fresh JobRegistry per app instance, so tests that
spin up their own app get isolated state without monkeypatching globals.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ren_sec.api.jobs import JobRegistry, OrchestratorFactory
from ren_sec.api.routes import build_router
from ren_sec.config import settings


def create_app(orchestrator_factory: OrchestratorFactory | None = None) -> FastAPI:
    """Construct a FastAPI app bound to a fresh JobRegistry."""
    registry = JobRegistry(orchestrator_factory=orchestrator_factory)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        settings.ensure_dirs()
        yield

    app = FastAPI(
        title="ReN SEC Intelligence Engine",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # dev-only — tighten before any non-local deploy
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(build_router(registry))
    # Stash the registry so tests / introspection can reach it without
    # repeating the build.
    app.state.registry = registry
    return app


# Module-level app for `uvicorn ren_sec.api.main:app`.
app = create_app()
