from __future__ import annotations

import hashlib
from datetime import date, datetime
from enum import StrEnum

from pydantic import Field, field_validator

from aqp.core.schemas.base import Contract, utcnow


class FactorFamily(StrEnum):
    VALUE = "value"
    MOMENTUM = "momentum"
    REVERSAL = "reversal"
    QUALITY = "quality"
    LOW_VOL = "low_vol"
    SIZE = "size"
    LIQUIDITY = "liquidity"
    GROWTH = "growth"
    MACRO = "macro"
    OTHER = "other"


class FactorStatus(StrEnum):
    PROPOSED = "proposed"      # created, not yet evaluated
    EVALUATED = "evaluated"    # in-sample stats computed
    REJECTED = "rejected"      # failed thresholds or critic review
    CANDIDATE = "candidate"    # passed in-sample + critic; eligible for signals
    PROMOTED = "promoted"      # human-approved after holdout; usable in production
    RETIRED = "retired"


class FactorSpec(Contract):
    """A factor is a DSL expression over PanelData fields plus its provenance.

    Convention: higher factor value => expected higher forward return. Encode
    direction in the expression itself (e.g. ``-rank(ret_5d)`` for reversal).
    """

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    expression: str = Field(min_length=1, max_length=2000)
    family: FactorFamily = FactorFamily.OTHER
    description: str = ""
    rationale: str = ""  # economic reason the factor should work
    author: str = "library"  # "library" | "human:<id>" | "agent:<name>"
    version: int = 1
    status: FactorStatus = FactorStatus.PROPOSED
    created_at: datetime = Field(default_factory=utcnow)

    @field_validator("expression")
    @classmethod
    def _strip(cls, v: str) -> str:
        return " ".join(v.split())

    @property
    def expression_hash(self) -> str:
        return hashlib.sha256(self.expression.encode()).hexdigest()[:16]


class FactorEvaluation(Contract):
    """Cross-sectional predictive statistics for one factor over one window."""

    factor_name: str
    expression_hash: str
    start: date
    end: date
    horizon_days: int = 1
    n_dates: int
    avg_coverage: float  # mean fraction of universe with a valid value
    ic_mean: float  # mean Spearman rank IC
    ic_std: float
    icir: float  # ic_mean / ic_std (per period, not annualised)
    ic_tstat_nw: float  # Newey-West t-stat of the IC series
    ic_hit_rate: float  # fraction of dates with IC > 0
    ic_decay: dict[int, float] = Field(default_factory=dict)  # horizon -> mean IC
    quantile_returns: list[float] = Field(default_factory=list)  # ann. mean ret, Q1..Qn
    long_short_sharpe: float = 0.0  # annualised, top minus bottom quantile, gross
    turnover: float = 0.0  # mean daily one-way turnover of top-quantile membership
    max_corr_to_existing: float | None = None  # vs registry, filled by registry
    passed: bool = False
    notes: list[str] = Field(default_factory=list)
