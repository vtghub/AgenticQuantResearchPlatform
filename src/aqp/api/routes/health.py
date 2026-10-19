"""Liveness, readiness and Prometheus metrics."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text

from aqp.api.deps import get_platform
from aqp.api.metrics import PENDING_BATCHES
from aqp.api.models import StatusOut
from aqp.core.logging import get_logger
from aqp.core.schemas import BatchStatus
from aqp.orchestration.platform import Platform

log = get_logger(__name__)
router = APIRouter(tags=["ops"])


def _platform(request: Request) -> Platform:
    # honour dependency overrides (tests) while letting these endpoints handle build errors
    override = request.app.dependency_overrides.get(get_platform)
    plat: Platform = override() if override is not None else get_platform(request)
    return plat


@router.get("/healthz", response_model=StatusOut)
def healthz() -> StatusOut:
    return StatusOut(status="ok")


@router.get("/readyz", response_model=StatusOut)
def readyz(request: Request) -> Response:
    try:
        plat = _platform(request)
        with plat.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # readiness must report, not raise
        log.warning("readyz.failed", error=str(exc))
        return JSONResponse({"status": "unavailable"}, status_code=503)
    return JSONResponse({"status": "ok"})


@router.get("/metrics")
def metrics(request: Request) -> Response:
    try:
        plat = _platform(request)
        PENDING_BATCHES.set(len(plat.oms.store.list_batches(BatchStatus.PENDING_APPROVAL)))
    except Exception as exc:  # metrics must still be served
        log.warning("metrics.pending_unavailable", error=str(exc))
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
