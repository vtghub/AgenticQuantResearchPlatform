"""Request/response models for the HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class StatusOut(BaseModel):
    status: str


class ApproveIn(BaseModel):
    approver: str = Field(min_length=1, description="'human:<id>' only; agents are refused")
    comment: str = ""


class ActivateIn(BaseModel):
    approver: str = Field(min_length=1)


class FactorDetailOut(BaseModel):
    spec: dict[str, Any]
    evaluation: dict[str, Any] | None = None


class StrategyOut(BaseModel):
    name: str
    status: str
    approved_by: str | None = None
    signal_spec: dict[str, Any]
    backtest: dict[str, Any] | None = None


class ResearchRunIn(BaseModel):
    lookback_days: int = Field(default=1500, ge=60)
    n_proposals: int = Field(default=3, ge=1, le=20)
    max_themes: int = Field(default=2, ge=1, le=10)
    strategy_name: str = "research_blend"


class RebalanceRunIn(BaseModel):
    as_of: str | None = Field(default=None, description="YYYY-MM-DD; default latest")
