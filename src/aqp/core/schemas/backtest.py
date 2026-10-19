from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import Field, model_validator

from aqp.core.schemas.base import Contract, new_id, utcnow


class BacktestConfig(Contract):
    start: date
    end: date
    rebalance: Literal["D", "W", "M"] = "W"
    construction: Literal["quantile_ls", "signal_weighted", "optimizer"] = "quantile_ls"
    quantile: float = Field(default=0.2, gt=0, le=0.5)  # top/bottom fraction for quantile_ls
    long_only: bool = False
    target_gross: float = Field(default=1.0, gt=0, le=4.0)  # sum |w|
    execution_lag_days: int = Field(default=1, ge=1)  # signal at close t trades at t+lag
    cost_bps: float = Field(default=5.0, ge=0)  # commission + fees, per unit traded
    slippage_bps: float = Field(default=5.0, ge=0)  # spread/impact proxy, per unit traded
    borrow_bps_annual: float = Field(default=50.0, ge=0)  # on short notional
    initial_capital: float = Field(default=1_000_000.0, gt=0)
    # Purged walk-forward CV
    n_folds: int = Field(default=5, ge=1, le=20)
    embargo_days: int = Field(default=5, ge=0)
    holdout_start: date | None = None  # dates >= holdout_start are locked unless allowed
    allow_holdout: bool = False

    @model_validator(mode="after")
    def _dates(self) -> BacktestConfig:
        if self.end <= self.start:
            raise ValueError("end must be after start")
        return self


class PerformanceMetrics(Contract):
    n_days: int
    total_return: float
    cagr: float
    ann_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float  # negative number, e.g. -0.23
    calmar: float
    hit_rate: float
    skew: float
    kurtosis: float  # excess
    avg_turnover: float  # mean one-way turnover per rebalance
    avg_gross: float
    avg_net: float
    total_cost_bps: float  # cumulative costs as bps of initial capital


class FoldMetrics(Contract):
    fold: int
    start: date
    end: date
    sharpe: float
    ann_return: float
    max_drawdown: float


class BacktestResult(Contract):
    run_id: str = Field(default_factory=lambda: new_id("bt"))
    strategy: str  # signal name
    config: BacktestConfig
    metrics: PerformanceMetrics
    folds: list[FoldMetrics] = Field(default_factory=list)
    fold_sharpe_std: float | None = None
    n_trials: int = 1  # trials registered for this research family (multiple testing)
    deflated_sharpe: float | None = None  # probability SR > 0 after deflation (0..1)
    probabilistic_sharpe: float | None = None
    used_holdout: bool = False
    created_at: datetime = Field(default_factory=utcnow)
    notes: list[str] = Field(default_factory=list)
