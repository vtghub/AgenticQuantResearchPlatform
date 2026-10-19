"""Performance metrics and multiple-testing-aware Sharpe statistics.

PSR / DSR follow Bailey & Lopez de Prado (2012, 2014). Sharpe ratios are annualised
with 252 periods at the API; the formulae internally use per-period Sharpe.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps

from aqp.core.schemas import PerformanceMetrics

ANN = 252
EULER_GAMMA = 0.5772156649015329


def _clean(x: float) -> float:
    return float(x) if np.isfinite(x) else 0.0


def max_drawdown(returns: pd.Series) -> float:
    eq = (1.0 + returns.fillna(0.0)).cumprod()
    dd = eq / eq.cummax() - 1.0
    return float(dd.min()) if len(dd) else 0.0


def compute_metrics(
    returns: pd.Series,
    turnover: pd.Series,
    weights: pd.DataFrame,
    costs: pd.Series,
    initial_capital: float,
) -> PerformanceMetrics:
    """Summarise a net daily return series.

    ``turnover``: one-way turnover per rebalance; ``weights``: daily post-drift
    weights; ``costs``: daily total cost as a fraction of NAV.
    """
    r = returns.dropna()
    n = len(r)
    if n == 0:
        return PerformanceMetrics(
            n_days=0, total_return=0.0, cagr=0.0, ann_vol=0.0, sharpe=0.0, sortino=0.0,
            max_drawdown=0.0, calmar=0.0, hit_rate=0.0, skew=0.0, kurtosis=0.0,
            avg_turnover=0.0, avg_gross=0.0, avg_net=0.0, total_cost_bps=0.0,
        )
    equity = (1.0 + r).cumprod()
    total = float(equity.iloc[-1] - 1.0)
    years = n / ANN
    cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0) if equity.iloc[-1] > 0 else -1.0
    sd = float(r.std(ddof=1)) if n > 1 else 0.0
    vol = sd * math.sqrt(ANN)
    sharpe = float(r.mean() / sd * math.sqrt(ANN)) if sd > 0 else 0.0
    downside = float(np.sqrt((np.minimum(r, 0.0) ** 2).mean()))
    sortino = float(r.mean() / downside * math.sqrt(ANN)) if downside > 0 else 0.0
    mdd = max_drawdown(r)
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    nav_prev = equity.shift(1).fillna(1.0)
    c = costs.reindex(r.index).fillna(0.0)
    cost_bps = float((c * nav_prev).sum() * 1e4)
    return PerformanceMetrics(
        n_days=n,
        total_return=_clean(total),
        cagr=_clean(cagr),
        ann_vol=_clean(vol),
        sharpe=_clean(sharpe),
        sortino=_clean(sortino),
        max_drawdown=_clean(mdd),
        calmar=_clean(calmar),
        hit_rate=float((r > 0).mean()),
        skew=_clean(float(sps.skew(r, bias=False))) if n > 2 else 0.0,
        kurtosis=_clean(float(sps.kurtosis(r, bias=False))) if n > 3 else 0.0,
        avg_turnover=_clean(float(turnover.mean())) if len(turnover) else 0.0,
        avg_gross=_clean(float(weights.abs().sum(axis=1).mean())) if len(weights) else 0.0,
        avg_net=_clean(float(weights.sum(axis=1).mean())) if len(weights) else 0.0,
        total_cost_bps=_clean(cost_bps),
    )


def probabilistic_sharpe_ratio(returns: pd.Series, sr_benchmark: float = 0.0) -> float:
    """P(true SR > ``sr_benchmark``) given sample skew/kurtosis (annualised benchmark)."""
    r = returns.dropna()
    n = len(r)
    if n < 4:
        return float("nan")
    sd = float(r.std(ddof=1))
    if sd == 0 or not np.isfinite(sd):
        return float("nan")
    sr = float(r.mean()) / sd
    return _psr_period(sr, n, float(sps.skew(r, bias=False)),
                       float(sps.kurtosis(r, fisher=False, bias=False)),
                       sr_benchmark / math.sqrt(ANN))


def _psr_period(sr: float, n: int, skew: float, kurt: float, sr_star: float) -> float:
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if denom <= 0:
        return float("nan")
    z = (sr - sr_star) * math.sqrt(n - 1) / math.sqrt(denom)
    return float(sps.norm.cdf(z))


def expected_max_sharpe(n_trials: int, trial_sharpe_std: float) -> float:
    """E[max of N iid Sharpe estimates] under the null (annualised units in/out)."""
    if n_trials <= 1 or trial_sharpe_std <= 0:
        return 0.0
    g = EULER_GAMMA
    return float(
        trial_sharpe_std
        * ((1 - g) * sps.norm.ppf(1 - 1.0 / n_trials)
           + g * sps.norm.ppf(1 - 1.0 / (n_trials * math.e)))
    )


def deflated_sharpe_ratio(returns: pd.Series, n_trials: int, trial_sharpe_std: float) -> float:
    """PSR against the expected maximum Sharpe of ``n_trials`` skill-less trials.

    ``trial_sharpe_std`` is the cross-trial std of *annualised* Sharpe ratios.
    More trials -> higher hurdle -> lower DSR.
    """
    return probabilistic_sharpe_ratio(returns, expected_max_sharpe(n_trials, trial_sharpe_std))
