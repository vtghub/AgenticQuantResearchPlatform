"""Portfolio construction: alpha cross-section -> risk-checked ``TargetPortfolio``.

The decision layer may only pick a risk-aversion *bucket*; it scales lambda within
[0.5, 2.0] and can never touch ``RiskLimits`` (limits are always loaded from config).
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from aqp.core.errors import DataError, OptimizationError
from aqp.core.interfaces import WeightFn
from aqp.core.logging import get_logger
from aqp.core.panel import PanelData
from aqp.core.schemas import OptimizerConfig, RiskLimits, TargetPortfolio
from aqp.portfolio.optimizer import OptimizationResult, optimize
from aqp.risk.checks import check_portfolio
from aqp.risk.limits import load_limits
from aqp.risk.model import RiskModelSnapshot, estimate_risk_model

log = get_logger(__name__)

RISK_AVERSION_BUCKETS: dict[str, float] = {"low": 0.5, "medium": 1.0, "high": 2.0}
ADV_WINDOW = 20


def bucket_multiplier(bucket: str | None) -> float:
    if bucket is None:
        return 1.0
    try:
        return RISK_AVERSION_BUCKETS[bucket]
    except KeyError:
        raise ValueError(
            f"unknown risk_aversion_bucket '{bucket}'; allowed: {sorted(RISK_AVERSION_BUCKETS)}"
        ) from None


def market_inputs(panel: PanelData, as_of: pd.Timestamp) -> tuple[pd.Series, pd.Series]:
    """(ADV20 dollar volume, last close) using rows <= as_of only."""
    dv = panel.field("dollar_volume").loc[:as_of].tail(ADV_WINDOW)
    adv = dv.mean(axis=0, skipna=True)
    close = panel.field("close").loc[:as_of]
    last_px = close.ffill().iloc[-1] if len(close) else pd.Series(dtype=float)
    return adv, last_px


def _optimize_with(  # noqa: PLR0917
    alpha: pd.Series,
    risk: RiskModelSnapshot,
    panel: PanelData,
    as_of: pd.Timestamp,
    nav: float,
    prev_weights: pd.Series | None,
    limits: RiskLimits,
    cfg: OptimizerConfig,
    multiplier: float,
) -> tuple[OptimizationResult, pd.Series, pd.Series, pd.Series]:
    adv, px = market_inputs(panel, as_of)
    sectors = panel.sector_of(panel.symbols)
    res = optimize(
        alpha, risk, limits, cfg, prev_weights=prev_weights, sectors=sectors, adv_dollar=adv,
        nav=nav, prices=px, risk_aversion_multiplier=multiplier,
    )
    return res, adv, px, sectors


def build_target_portfolio(
    strategy: str,
    alpha_today: pd.Series,
    panel: PanelData,
    as_of: pd.Timestamp | str | date,
    nav: float,
    *,
    prev_weights: pd.Series | None = None,
    limits: RiskLimits | None = None,
    opt_config: OptimizerConfig | None = None,
    risk_aversion_bucket: str | None = None,
) -> TargetPortfolio:
    ts = pd.Timestamp(as_of)
    mult = bucket_multiplier(risk_aversion_bucket)  # validates before any heavy work
    lim = limits or load_limits(strategy)
    cfg = opt_config or OptimizerConfig()
    risk = estimate_risk_model(panel, ts)
    res, adv, px, sectors = _optimize_with(
        alpha_today, risk, panel, ts, nav, prev_weights, lim, cfg, mult
    )
    check = check_portfolio(
        res.weights, lim, risk=risk, sectors=sectors, prev_weights=prev_weights,
        adv_dollar=adv, nav=nav, prices=px,
    )
    status = res.status if not res.relaxed else f"{res.status}_relaxed:{','.join(res.relaxed)}"
    weights = {str(k): float(v) for k, v in res.weights.items() if v != 0.0}
    return TargetPortfolio(
        strategy=strategy,
        as_of=ts.date(),
        nav=nav,
        weights=weights,
        expected_alpha=res.expected_alpha,
        ex_ante_vol=res.ex_ante_vol,
        risk_check=check,
        risk_aversion_bucket=risk_aversion_bucket,
        solver_status=status,
    )


def optimizer_weight_fn(
    limits: RiskLimits,
    opt_config: OptimizerConfig,
    *,
    nav: float = 1e8,
    risk_refresh: str = "M",
) -> WeightFn:
    """Adapter for the backtest engine. The risk model is re-estimated once per
    ``risk_refresh`` period (pandas period alias) using data up to the first rebalance
    date in that period, so it is never look-ahead. If the model cannot be estimated
    (warm-up) or the optimiser fails, the previous book is held and a warning logged.
    """
    cache: dict[pd.Period, RiskModelSnapshot] = {}

    def fn(
        as_of: pd.Timestamp, alpha: pd.Series, prev_weights: pd.Series, panel: PanelData
    ) -> pd.Series:
        ts = pd.Timestamp(as_of)
        key = ts.to_period(risk_refresh)
        risk = cache.get(key)
        try:
            if risk is None:
                risk = estimate_risk_model(panel, ts)
                cache[key] = risk
            res, _, _, _ = _optimize_with(
                alpha, risk, panel, ts, nav, prev_weights, limits, opt_config, 1.0
            )
        except (DataError, OptimizationError) as exc:
            log.warning("weight_fn_hold_previous", as_of=str(ts.date()), error=str(exc))
            return prev_weights.copy()
        return res.weights

    return fn
