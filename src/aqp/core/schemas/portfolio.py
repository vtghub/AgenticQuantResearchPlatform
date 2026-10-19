from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import Field

from aqp.core.schemas.base import Contract, new_id, utcnow
from aqp.core.schemas.risk import RiskCheckResult


class OptimizerConfig(Contract):
    """Mean-variance with costs:  max  a'w - λ w'Σw - κ·|w - w0|₁  s.t. RiskLimits."""

    risk_aversion: float = Field(default=10.0, gt=0)
    tcost_bps: float = Field(default=10.0, ge=0)  # linear cost penalty per unit traded
    alpha_scale: float = Field(default=0.02, gt=0)  # annualised alpha per 1σ of signal
    solver: Literal["CLARABEL", "OSQP", "SCS", "ECOS"] = "CLARABEL"
    vol_target: bool = True  # scale result to RiskLimits.target_ann_vol (never above max)


class TargetPortfolio(Contract):
    id: str = Field(default_factory=lambda: new_id("tp"))
    strategy: str
    as_of: date
    nav: float
    weights: dict[str, float]  # symbol -> fraction of NAV (signed)
    expected_alpha: float | None = None  # annualised
    ex_ante_vol: float | None = None  # annualised
    risk_check: RiskCheckResult
    risk_aversion_bucket: str | None = None  # from decision layer (bounded)
    solver_status: str = "optimal"
    created_at: datetime = Field(default_factory=utcnow)

    @property
    def gross(self) -> float:
        return float(sum(abs(w) for w in self.weights.values()))

    @property
    def net(self) -> float:
        return float(sum(self.weights.values()))
