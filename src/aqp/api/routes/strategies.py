"""Strategy registry and (human) activation."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from aqp.api.deps import PlatformDep, UserDep, check_identity
from aqp.api.models import ActivateIn, StrategyOut
from aqp.orchestration.platform import Platform

router = APIRouter(prefix="/strategies", tags=["strategies"])


def _out(row: dict[str, object]) -> StrategyOut:
    return StrategyOut.model_validate({k: row[k] for k in (
        "name", "status", "approved_by", "signal_spec", "backtest")})


def _find(platform: Platform, name: str) -> StrategyOut:
    for row in platform.strategies.list():
        if row["name"] == name:
            return _out(row)
    raise HTTPException(404, f"unknown strategy '{name}'")


@router.get("", response_model=list[StrategyOut])
def list_strategies(platform: PlatformDep) -> list[StrategyOut]:
    return [_out(r) for r in platform.strategies.list()]


@router.get("/{name}", response_model=StrategyOut)
def get_strategy(name: str, platform: PlatformDep) -> StrategyOut:
    return _find(platform, name)


@router.post("/{name}/activate", response_model=StrategyOut)
def activate(name: str, body: ActivateIn, platform: PlatformDep, user: UserDep) -> StrategyOut:
    check_identity(body.approver, user)
    _find(platform, name)  # 404 first
    platform.strategies.activate(name, body.approver)  # ApprovalRequired -> 403
    return _find(platform, name)
