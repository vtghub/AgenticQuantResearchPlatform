"""FastAPI application (thin: orchestration lives in aqp.orchestration).

No built-in authentication; see :mod:`aqp.api.deps` for the identity contract.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from aqp.api.metrics import metrics_middleware
from aqp.api.routes import agents, batches, factors, health, jobs, strategies
from aqp.core.config import get_settings
from aqp.core.errors import ApprovalRequired, AQPError, ExecutionError
from aqp.core.logging import configure_logging


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    s = get_settings()
    configure_logging(s.log_level, s.log_json)
    yield  # the Platform is built lazily on first use (aqp.api.deps.get_platform)


def _err(status: int, exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": str(exc), "error": type(exc).__name__}, status_code=status)


async def _approval(_: Request, exc: Exception) -> JSONResponse:
    return _err(403, exc)


async def _conflict(_: Request, exc: Exception) -> JSONResponse:
    return _err(409, exc)


def create_app() -> FastAPI:
    app = FastAPI(title="AQP", version="0.1.0", lifespan=lifespan)
    app.middleware("http")(metrics_middleware)
    app.add_exception_handler(ApprovalRequired, _approval)
    app.add_exception_handler(ExecutionError, _conflict)
    app.add_exception_handler(AQPError, _conflict)
    for r in (health.router, factors.router, strategies.router, batches.router,
              agents.router, jobs.router):
        app.include_router(r)
    return app


app = create_app()
