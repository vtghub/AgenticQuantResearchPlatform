from __future__ import annotations

from enum import StrEnum

from pydantic import Field, model_validator

from aqp.core.schemas.base import Contract


class Severity(StrEnum):
    WARN = "warn"  # logged + escalated, does not block
    HARD = "hard"  # blocks the action


class RiskLimits(Contract):
    """Declarative limits, loaded from config/limits.yaml. Weights are fractions of NAV.

    These are *hard* constraints in the optimizer and re-checked pre-trade.
    Nothing agentic may modify them at runtime.
    """

    max_gross: float = Field(default=2.0, gt=0)
    max_net_abs: float = Field(default=0.10, ge=0)
    max_position: float = Field(default=0.03, gt=0)  # |w_i|
    max_sector_net_abs: float = Field(default=0.10, ge=0)
    max_beta_abs: float = Field(default=0.10, ge=0)
    max_turnover: float = Field(default=0.50, ge=0)  # sum |Δw| per rebalance
    target_ann_vol: float = Field(default=0.10, gt=0)  # optimizer risk target
    max_ann_vol: float = Field(default=0.15, gt=0)  # hard ceiling on ex-ante vol
    max_adv_participation: float = Field(default=0.05, gt=0, le=1)  # trade / ADV20
    min_price: float = Field(default=5.0, ge=0)
    max_names: int = Field(default=200, ge=1)
    long_only: bool = False

    @model_validator(mode="after")
    def _vol_order(self) -> RiskLimits:
        if self.target_ann_vol > self.max_ann_vol:
            raise ValueError("target_ann_vol must not exceed max_ann_vol")
        return self


class LimitBreach(Contract):
    limit: str
    value: float
    threshold: float
    severity: Severity = Severity.HARD
    detail: str = ""


class RiskCheckResult(Contract):
    passed: bool
    breaches: list[LimitBreach] = Field(default_factory=list)
    ex_ante_vol: float | None = None
    beta: float | None = None
    gross: float | None = None
    net: float | None = None

    @property
    def hard_breaches(self) -> list[LimitBreach]:
        return [b for b in self.breaches if b.severity == Severity.HARD]
