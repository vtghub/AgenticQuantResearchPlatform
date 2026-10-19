"""Agent audit trail and decision calibration."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from aqp.api.deps import PlatformDep

router = APIRouter(tags=["audit"])


@router.get("/agents/runs")
def agent_runs(
    platform: PlatformDep, agent: str | None = None, limit: int = Query(50, ge=1, le=500)
) -> list[dict[str, object]]:
    return [r.model_dump(mode="json") for r in platform.agent_runs.recent(agent, limit)]


@router.get("/decisions/{decision_type}/calibration")
def calibration(
    decision_type: str, platform: PlatformDep, provider: str | None = None
) -> dict[str, object]:
    try:
        platform.decisions.registry.get(decision_type)
    except Exception as exc:  # registry raises for unknown types
        raise HTTPException(404, f"unknown decision type '{decision_type}'") from exc
    return platform.decisions.calibration_report(decision_type, provider).model_dump(mode="json")
