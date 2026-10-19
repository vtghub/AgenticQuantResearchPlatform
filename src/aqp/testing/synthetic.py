"""Deterministic synthetic market with *planted* alpha, for offline tests and demos.

Return model per symbol i, day t (all shocks Gaussian, seeded):

    r[i,t] = beta_i * mkt[t] + sec[s(i), t]
             + ALPHA_VALUE  * z(book_to_market)[i, t-1]
             + ALPHA_REVERSAL * (-z(ret_5d))[i, t-1]
             + eps[i,t]

so ``book_to_market`` (a slowly varying "fundamental", released with a filing
lag) and short-term reversal genuinely predict next-day returns, while
``noise_field`` is pure noise. Tests can assert the platform finds the planted
factors and rejects noise; a membership mask with additions/deletions exercises
survivorship handling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from aqp.core.panel import PanelData

SECTORS = ("Tech", "Health", "Financials", "Energy", "Industrials", "Consumer")


@dataclass(frozen=True)
class SyntheticSpec:
    n_symbols: int = 60
    n_days: int = 756  # ~3 years
    start: str = "2019-01-02"
    seed: int = 7
    alpha_value: float = 0.0006  # daily return per 1σ of value signal
    alpha_reversal: float = 0.0008
    idio_vol: float = 0.015
    mkt_vol: float = 0.010
    sector_vol: float = 0.006
    churn: bool = True  # random index additions/deletions


def make_panel(spec: SyntheticSpec | None = None) -> PanelData:
    spec = spec or SyntheticSpec()
    rng = np.random.default_rng(spec.seed)
    dates = pd.bdate_range(spec.start, periods=spec.n_days)
    symbols = [f"S{i:03d}" for i in range(spec.n_symbols)]
    n, T = spec.n_symbols, spec.n_days

    sectors = pd.Series([SECTORS[i % len(SECTORS)] for i in range(n)], index=symbols)
    sec_idx = np.array([SECTORS.index(s) for s in sectors])
    beta = rng.normal(1.0, 0.3, n)

    mkt = rng.normal(0.0003, spec.mkt_vol, T)
    sec = rng.normal(0.0, spec.sector_vol, (T, len(SECTORS)))
    eps = rng.normal(0.0, spec.idio_vol, (T, n))

    # Slow "fundamental": AR(1) per symbol, updated quarterly (filing step function)
    btm_latent = np.zeros((T, n))
    btm_latent[0] = rng.normal(0, 1, n)
    for t in range(1, T):
        btm_latent[t] = 0.995 * btm_latent[t - 1] + rng.normal(0, 0.1, n)
    quarter_starts = np.arange(0, T, 63)
    btm = np.repeat(btm_latent[quarter_starts], 63, axis=0)[:T]  # known value, step-wise

    def zs(x: np.ndarray) -> np.ndarray:
        mu = np.nanmean(x, axis=1, keepdims=True)
        sd = np.nanstd(x, axis=1, keepdims=True)
        return (x - mu) / np.where(sd == 0, 1, sd)

    rets = np.zeros((T, n))
    for t in range(T):
        r = beta * mkt[t] + sec[t, sec_idx] + eps[t]
        if t >= 1:
            r += spec.alpha_value * zs(btm[t - 1 : t])[0]
        if t >= 6:
            past5 = rets[t - 5 : t].sum(axis=0)
            r += spec.alpha_reversal * -zs(past5[None, :])[0]
        rets[t] = r

    adj_close = 50.0 * np.exp(np.cumsum(np.log1p(rets), axis=0))
    intraday = np.abs(rng.normal(0, 0.008, (T, n)))
    close = adj_close  # no splits/dividends in synthetic data
    open_ = close / (1 + rng.normal(0, 0.004, (T, n)))
    high = np.maximum(open_, close) * (1 + intraday)
    low = np.minimum(open_, close) * (1 - intraday)
    volume = np.exp(rng.normal(14, 0.5, (T, n))).round()
    noise = rng.normal(0, 1, (T, n))

    def frame(a: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(a, index=dates, columns=symbols)

    universe = frame(np.ones((T, n), dtype=bool)).astype(bool)
    if spec.churn:
        # 10% of names join late, 10% leave early
        k = max(1, n // 10)
        for s in rng.choice(symbols, k, replace=False):
            universe.loc[: dates[T // 3], s] = False
        for s in rng.choice(symbols, k, replace=False):
            universe.loc[dates[2 * T // 3] :, s] = False

    fields = {
        "open": frame(open_),
        "high": frame(high),
        "low": frame(low),
        "close": frame(close),
        "adj_close": frame(adj_close),
        "volume": frame(volume),
        "book_to_market": frame(btm),
        "shares_outstanding": frame(np.repeat(rng.uniform(1e8, 5e9, (1, n)), T, axis=0)),
        "noise_field": frame(noise),
    }
    return PanelData(fields=fields, universe=universe, sectors=sectors)
