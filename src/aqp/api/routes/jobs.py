"""Synchronous research / rebalance runs. Dev/test only: production uses CLI CronJobs."""

from __future__ import annotations

from datetime import date, timedelta

from fastapi import APIRouter, HTTPException

from aqp.api.deps import PlatformDep, require_dev_env
from aqp.api.models import RebalanceRunIn, ResearchRunIn
from aqp.orchestration.rebalance import RebalancePipeline
from aqp.orchestration.research import ResearchCycle

router = APIRouter(tags=["jobs"])


@router.post("/research/run")
def run_research(body: ResearchRunIn, platform: PlatformDep) -> dict[str, object]:
    require_dev_env(platform)
    end = date.today()
    panel = platform.load_panel(end - timedelta(days=body.lookback_days), end)
    rep = ResearchCycle(platform).run(
        panel, n_proposals=body.n_proposals, max_themes=body.max_themes,
        strategy_name=body.strategy_name,
    )
    return rep.to_dict()


@router.post("/rebalance/{strategy}")
def run_rebalance(
    strategy: str, platform: PlatformDep, body: RebalanceRunIn | None = None
) -> dict[str, object]:
    require_dev_env(platform)
    if not any(r["name"] == strategy for r in platform.strategies.list()):
        raise HTTPException(404, f"unknown strategy '{strategy}'")
    as_of = date.fromisoformat(body.as_of) if body and body.as_of else None
    return RebalancePipeline(platform).run(strategy, as_of=as_of).to_dict()
