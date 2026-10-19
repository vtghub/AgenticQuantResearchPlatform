"""Combine factor panels into one cross-sectional alpha score.

Per factor: mask to universe -> winsorise (z) -> cross-sectional z-score -> neutralise
(sector demean / beta residual, re-standardised after each) -> weighted combination
-> final cross-sectional z-score -> optional EWM smoothing (re-standardised).

Look-ahead discipline for data-driven weights (``ic_weighted``, ``ridge``)
------------------------------------------------------------------------
The label for a signal formed at close ``s`` is ``panel.forward_returns(h)[s]`` =
``P(s+1+h)/P(s+1) - 1``, only fully realised at the close of ``s + h + 1``. Therefore
the weights applied at date ``t`` may use only observations with
``s <= t - h - 1`` (``h`` = ``horizon``, default 1). The IC series is shifted by
``h + 1`` before the trailing window is taken, and ridge fits at ``t`` only see rows
``s <= t - h - 1``. ``build_signal(panel.slice(end=t))`` therefore equals
``build_signal(panel)`` at ``t`` (tested).

Missing data: a factor missing for a name simply drops out of that name's weighted
average (weights renormalised by the sum of |w| of available factors). Warm-up dates
with no usable weights give NaN alpha (conservative; no equal-weight fallback).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from aqp.core.errors import DataError
from aqp.core.panel import PanelData
from aqp.core.schemas import SignalSpec
from aqp.core.stats import (
    cs_demean_by_group,
    cs_winsorize,
    cs_zscore,
    ewma_beta,
    rank_ic,
)

MIN_RIDGE_OBS = 500  # pooled (date, name) rows required for a ridge fit
MIN_IC_DATES = 20


@dataclass
class SignalOutput:
    alpha: pd.DataFrame  # dates x symbols, ~N(0,1) per date within the universe
    weights: pd.DataFrame  # dates x factors; weights applied at each date (|w| sums to 1)


def _beta_residual(z: pd.DataFrame, beta: pd.DataFrame) -> pd.DataFrame:
    """Per-date cross-sectional regression residual of ``z`` on ``beta``."""
    ok = z.notna()
    zc = z.sub(z.mean(axis=1), axis=0)
    b = beta.where(ok)
    bc = b.sub(b.mean(axis=1), axis=0).fillna(0.0).where(ok)  # missing beta -> no adjustment
    slope = (zc * bc).sum(axis=1) / (bc**2).sum(axis=1).replace(0.0, np.nan)
    return zc.sub(bc.mul(slope.fillna(0.0), axis=0))


def _prepare_factor(
    f: pd.DataFrame,
    panel: PanelData,
    spec: SignalSpec,
    beta: pd.DataFrame | None,
) -> pd.DataFrame:
    f = f.reindex(index=panel.dates, columns=panel.symbols).astype(float)
    z = cs_zscore(cs_winsorize(panel.masked(f), spec.winsorize_z))
    for kind in spec.neutralize:
        if kind == "sector":
            z = cs_zscore(cs_demean_by_group(z, panel.sectors))
        elif beta is not None:
            z = cs_zscore(_beta_residual(z, beta))
    return z


def _market_beta(panel: PanelData) -> pd.DataFrame:
    ret = panel.field("ret_1d")
    mkt = ret.where(panel.universe).mean(axis=1)  # equal-weighted universe return, <= t
    return ewma_beta(ret, mkt)


def _ic_weights(
    zs: list[pd.DataFrame], fwd: pd.DataFrame, lookback: int, horizon: int, dates: pd.DatetimeIndex
) -> np.ndarray:
    cols = []
    for z in zs:
        ic = rank_ic(z, fwd).reindex(dates)
        # value at t = IC of s = t-h-1 (label fully realised by t); window is trailing.
        lagged = ic.shift(horizon + 1)
        cols.append(lagged.rolling(lookback, min_periods=MIN_IC_DATES).mean().to_numpy())
    w = np.clip(np.nan_to_num(np.column_stack(cols), nan=0.0), 0.0, None)
    return np.asarray(w, dtype=float)


def _ridge_weights(
    zs: list[pd.DataFrame],
    fwd: pd.DataFrame,
    panel: PanelData,
    *,
    lookback: int,
    horizon: int,
    ridge_alpha: float,
) -> np.ndarray:
    dates = panel.dates
    T, K = len(dates), len(zs)
    X = np.stack([z.to_numpy() for z in zs], axis=2)  # T x N x K
    y = cs_zscore(panel.masked(fwd)).to_numpy()
    valid = ~np.isnan(X).any(axis=2) & ~np.isnan(y)
    X0 = np.where(valid[:, :, None], np.nan_to_num(X), 0.0)
    y0 = np.where(valid, np.nan_to_num(y), 0.0)
    xtx = np.cumsum(np.einsum("tnk,tnl->tkl", X0, X0), axis=0)
    xty = np.cumsum(np.einsum("tnk,tn->tk", X0, y0), axis=0)
    cnt = np.cumsum(valid.sum(axis=1))
    # Refit on the first trading day of each month (causal: needs no knowledge of the future
    # calendar, unlike "last day of month", so truncating the panel cannot change refit dates).
    month_start = pd.Series(np.arange(T), index=dates).groupby(dates.to_period("M")).min()
    w = np.full((T, K), np.nan)
    for p in month_start.to_numpy():
        hi = int(p) - horizon - 1  # last label realised by p
        lo = hi - lookback  # exclusive lower bound (prefix-sum index)
        if hi < 0:
            continue
        a = xtx[hi] - (xtx[lo] if lo >= 0 else 0.0)
        b = xty[hi] - (xty[lo] if lo >= 0 else 0.0)
        n = cnt[hi] - (cnt[lo] if lo >= 0 else 0)
        if n < MIN_RIDGE_OBS:
            continue
        w[p] = np.linalg.solve(a + ridge_alpha * n * np.eye(K), b)
    out = pd.DataFrame(w).ffill().to_numpy()  # coefficient fitted at p holds until next refit
    return np.asarray(out, dtype=float)


def build_signal(
    spec: SignalSpec,
    factor_values: Mapping[str, pd.DataFrame],
    panel: PanelData,
    *,
    horizon: int = 1,
    ridge_alpha: float = 0.1,
) -> SignalOutput:
    """Build the alpha frame for ``spec``. See module docstring for timing rules."""
    missing = [f for f in spec.factors if f not in factor_values]
    if missing:
        raise DataError(f"missing factor values for {missing}")
    beta = _market_beta(panel) if "beta" in spec.neutralize else None
    zs = [_prepare_factor(factor_values[f], panel, spec, beta) for f in spec.factors]
    dates = panel.dates
    K = len(zs)

    if spec.weighting == "equal":
        w = np.full((len(dates), K), 1.0 / K)
    elif spec.weighting == "manual":
        assert spec.manual_weights is not None
        w = np.tile([spec.manual_weights[f] for f in spec.factors], (len(dates), 1)).astype(float)
    else:
        fwd = panel.forward_returns(horizon)
        if spec.weighting == "ic_weighted":
            w = _ic_weights(zs, fwd, spec.ic_lookback_days, horizon, dates)
        else:
            w = _ridge_weights(
                zs, fwd, panel, lookback=spec.ic_lookback_days, horizon=horizon,
                ridge_alpha=ridge_alpha,
            )
    w = np.nan_to_num(w, nan=0.0)
    tot = np.abs(w).sum(axis=1, keepdims=True)
    w = np.divide(w, tot, out=np.zeros_like(w), where=tot > 0)

    Z = np.stack([z.to_numpy() for z in zs], axis=2)
    ok = ~np.isnan(Z)
    num = np.einsum("tnk,tk->tn", np.where(ok, Z, 0.0), w)
    den = np.einsum("tnk,tk->tn", ok.astype(float), np.abs(w))
    comb = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    alpha = cs_zscore(pd.DataFrame(comb, index=dates, columns=panel.symbols))
    if spec.smoothing_halflife is not None:
        alpha = cs_zscore(alpha.ewm(halflife=spec.smoothing_halflife, min_periods=1).mean())
    alpha = panel.masked(alpha)
    wdf = pd.DataFrame(w, index=dates, columns=list(spec.factors))
    return SignalOutput(alpha=alpha, weights=wdf)
