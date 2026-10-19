"""Linear transaction-cost model (pure functions).

Cost of a rebalance = (cost_bps + slippage_bps) / 1e4 * sum|dw|, where dw is the
change in NAV-fraction weights (so a full flip of a 1.0-gross book costs 2x). Short
positions additionally pay a daily borrow fee on short notional. Costs are
expressed as a fraction of NAV and are always applied by the engine.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

TRADING_DAYS = 252

FloatArray = NDArray[np.float64]


def trade_cost(delta_w: FloatArray, cost_bps: float, slippage_bps: float) -> float:
    """Fraction of NAV paid to trade ``delta_w`` (signed weight changes)."""
    return float((cost_bps + slippage_bps) / 1e4 * np.abs(delta_w).sum())


def one_way_turnover(delta_w: FloatArray) -> float:
    """One-way turnover = half of the traded notional (sum|dw| / 2)."""
    return float(np.abs(delta_w).sum() / 2.0)


def daily_borrow_cost(weights: FloatArray, borrow_bps_annual: float,
                      periods: int = TRADING_DAYS) -> float:
    """One day's borrow fee (fraction of NAV) on the short notional of ``weights``."""
    short_notional = float(np.clip(-weights, 0.0, None).sum())
    return short_notional * borrow_bps_annual / 1e4 / periods


def borrow_cost_rows(weights: FloatArray, borrow_bps_annual: float,
                     periods: int = TRADING_DAYS) -> FloatArray:
    """Vectorised ``daily_borrow_cost`` for a (days x symbols) matrix of start-of-day weights."""
    short = np.clip(-weights, 0.0, None).sum(axis=1)
    out: FloatArray = short * borrow_bps_annual / 1e4 / periods
    return out
