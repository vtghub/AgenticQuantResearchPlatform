"""Cheap sanity diagnostics for an alpha frame (run before backtesting it)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aqp.core.panel import PanelData
from aqp.core.schemas.base import Contract
from aqp.core.stats import cs_rank


class SignalDiagnostics(Contract):
    n_dates: int
    coverage: float  # mean share of universe names with a finite alpha
    nan_fraction: float  # share of universe cells that are NaN
    mean_xs_mean: float  # average cross-sectional mean (should be ~0)
    mean_xs_std: float  # average cross-sectional std (should be ~1 for a z-score)
    rank_autocorr_1: float
    rank_autocorr_5: float
    implied_turnover: float  # mean daily one-way turnover of |alpha|-normalised weights
    flags: list[str]

    @property
    def ok(self) -> bool:
        return not self.flags


def _rank_autocorr(alpha: pd.DataFrame, lag: int) -> float:
    r = cs_rank(alpha)
    c = r.corrwith(r.shift(lag), axis=1).dropna()
    return float(c.mean()) if len(c) else float("nan")


def validate_signal(alpha: pd.DataFrame, panel: PanelData) -> SignalDiagnostics:
    a = panel.masked(alpha.reindex(index=panel.dates, columns=panel.symbols))
    univ = panel.universe.to_numpy()
    n_univ = univ.sum(axis=1)
    finite = a.notna().to_numpy() & univ
    live = n_univ > 0
    cov = (finite.sum(axis=1)[live] / n_univ[live]) if live.any() else np.array([0.0])
    has_any = a.notna().any(axis=1)
    a_live = a.loc[has_any]
    mu = a_live.mean(axis=1)
    sd = a_live.std(axis=1, ddof=0)
    w = a_live.div(a_live.abs().sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    turn = (w.diff().abs().sum(axis=1) / 2.0).iloc[1:]
    ac1, ac5 = _rank_autocorr(a_live, 1), _rank_autocorr(a_live, 5)
    nan_frac = 1.0 - float(finite.sum() / max(univ.sum(), 1))
    out = SignalDiagnostics(
        n_dates=int(has_any.sum()),
        coverage=float(cov.mean()),
        nan_fraction=nan_frac,
        mean_xs_mean=float(mu.abs().mean()) if len(mu) else float("nan"),
        mean_xs_std=float(sd.mean()) if len(sd) else float("nan"),
        rank_autocorr_1=ac1,
        rank_autocorr_5=ac5,
        implied_turnover=float(turn.mean()) if len(turn) else float("nan"),
        flags=[],
    )
    flags: list[str] = []
    if out.n_dates == 0:
        flags.append("empty_signal")
    else:
        if out.coverage < 0.8:
            flags.append("low_coverage")
        if out.nan_fraction > 0.2:
            flags.append("high_nan_fraction")
        if out.mean_xs_mean > 0.1:
            flags.append("not_demeaned")
        if not 0.8 <= out.mean_xs_std <= 1.2:
            flags.append("not_standardised")
        if np.isfinite(ac1) and ac1 < 0.0:
            flags.append("negative_rank_autocorr")
        if np.isfinite(out.implied_turnover) and out.implied_turnover > 0.3:
            flags.append("high_turnover")
    return out.model_copy(update={"flags": flags})
