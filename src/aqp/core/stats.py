"""Shared, vectorised cross-sectional statistics used by factors, signals and backtests.

All functions take wide frames (dates x symbols) and operate row-wise
(cross-section) unless the name says otherwise. NaNs are ignored, never filled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cs_rank(df: pd.DataFrame, pct: bool = True) -> pd.DataFrame:
    """Cross-sectional rank per date, in (0, 1] when ``pct``."""
    return df.rank(axis=1, pct=pct)


def cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1, ddof=0).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0)


def cs_winsorize(df: pd.DataFrame, z: float = 3.0) -> pd.DataFrame:
    """Clip each row at mean ± z·std (computed on that row)."""
    mu = df.mean(axis=1)
    sd = df.std(axis=1, ddof=0)
    return df.clip(lower=mu - z * sd, upper=mu + z * sd, axis=0)


def cs_demean_by_group(df: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Subtract the per-date group mean (e.g. sector neutralisation)."""
    g = groups.reindex(df.columns).fillna("Unknown")
    out = df.copy()
    for label in g.unique():
        cols = g.index[g == label]
        out[cols] = df[cols].sub(df[cols].mean(axis=1), axis=0)
    return out


def rank_ic(factor: pd.DataFrame, fwd: pd.DataFrame, min_obs: int = 10) -> pd.Series:
    """Per-date Spearman correlation between factor and forward returns."""
    f, r = factor.align(fwd, join="inner")
    valid = f.notna() & r.notna()
    f = f.where(valid)
    r = r.where(valid)
    ic = cs_rank(f).corrwith(cs_rank(r), axis=1)
    return ic.where(valid.sum(axis=1) >= min_obs).dropna()


def newey_west_tstat(x: pd.Series | np.ndarray, lags: int | None = None) -> float:
    """t-stat of the mean of ``x`` with Newey-West (Bartlett) HAC standard error."""
    a = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = a.size
    if n < 3:
        return float("nan")
    if lags is None:
        lags = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    e = a - a.mean()
    gamma0 = float(e @ e) / n
    s = gamma0
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        s += 2.0 * w * float(e[k:] @ e[:-k]) / n
    se = np.sqrt(max(s, 1e-18) / n)
    return float(a.mean() / se)


def ewma_beta(returns: pd.DataFrame, market: pd.Series, halflife: int = 63,
              min_periods: int = 63) -> pd.DataFrame:
    """Rolling EW beta of each column to ``market`` (time-series, uses data up to t)."""
    m = market.reindex(returns.index)
    cov = returns.ewm(halflife=halflife, min_periods=min_periods).cov(m)
    var = m.ewm(halflife=halflife, min_periods=min_periods).var()
    return cov.div(var, axis=0)


def annualise_sharpe(daily: pd.Series, periods: int = 252) -> float:
    d = daily.dropna()
    sd = d.std(ddof=1)
    if d.empty or not np.isfinite(sd) or sd == 0:
        return 0.0
    return float(d.mean() / sd * np.sqrt(periods))
