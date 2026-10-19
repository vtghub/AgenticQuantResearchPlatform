from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from aqp.core.schemas.base import Contract


class SignalSpec(Contract):
    """How to turn one or more factors into a single cross-sectional alpha score.

    Pipeline per date: factor -> winsorize(z) -> cross-sectional z-score ->
    neutralize -> combine (weights) -> final z-score.  Output is a wide frame of
    alpha scores (mean 0, std 1 across the universe each date).
    """

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    factors: list[str] = Field(min_length=1)
    weighting: Literal["equal", "ic_weighted", "ridge", "manual"] = "equal"
    manual_weights: dict[str, float] | None = None
    ic_lookback_days: int = Field(default=252, ge=20)
    neutralize: list[Literal["sector", "beta"]] = Field(default=["sector"])
    winsorize_z: float = Field(default=3.0, gt=0)
    smoothing_halflife: int | None = Field(default=None, ge=1)  # EWM on final score

    @model_validator(mode="after")
    def _check_manual(self) -> SignalSpec:
        if self.weighting == "manual" and (
            not self.manual_weights or set(self.manual_weights) != set(self.factors)
        ):
            raise ValueError("manual weighting requires a weight for every factor")
        return self
