"""Capital allocation across strategies (fractions summing to 1)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize

Method = Literal["inverse_vol", "risk_parity", "equal"]


def _apply_caps(w: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """Water-filling: clip at caps and redistribute the excess pro rata to uncapped names."""
    if caps.sum() < 1.0 - 1e-9:
        raise ValueError("caps sum to less than 1; cannot fully allocate capital")
    w = w.copy()
    for _ in range(len(w) + 1):
        over = w > caps + 1e-12
        if not over.any():
            break
        w[over] = caps[over]
        free = ~over & (w < caps - 1e-12)
        excess = 1.0 - w.sum()
        if not free.any() or excess <= 0:
            break
        base = w[free] if w[free].sum() > 0 else np.ones(int(free.sum()))
        w[free] += excess * base / base.sum()
    return w


def _erc(cov: np.ndarray) -> np.ndarray:
    """Equal-risk-contribution weights: min 0.5 x'Sx - (1/n) sum log x, then normalise."""
    n = cov.shape[0]
    x0 = 1.0 / np.sqrt(np.diag(cov))

    def f(x: np.ndarray) -> tuple[float, np.ndarray]:
        sx = cov @ x
        return float(0.5 * x @ sx - np.log(x).sum() / n), sx - 1.0 / (n * x)

    res = minimize(f, x0 / x0.sum(), jac=True, method="L-BFGS-B", bounds=[(1e-9, None)] * n)
    x = np.asarray(res.x, dtype=float)
    return np.asarray(x / x.sum())


def allocate(
    strategy_returns: pd.DataFrame,
    method: Method = "inverse_vol",
    caps: dict[str, float] | None = None,
    lookback: int = 252,
) -> dict[str, float]:
    """Capital fractions per strategy (columns of ``strategy_returns``, daily returns).

    ``risk_parity`` is equal risk contribution on the sample covariance (lightly
    ridge-regularised). Caps are applied afterwards by water-filling, so a capped
    allocation is no longer exactly ERC. Raises ValueError on an unknown method or
    infeasible caps.
    """
    cols = [str(c) for c in strategy_returns.columns]
    n = len(cols)
    if n == 0:
        return {}
    if method not in ("inverse_vol", "risk_parity", "equal"):
        raise ValueError(f"unknown allocation method '{method}'")
    rets = strategy_returns.tail(lookback)
    if method == "equal" or n == 1 or len(rets.dropna(how="all")) < 3:
        w = np.full(n, 1.0 / n)
    else:
        vol = rets.std(ddof=1).fillna(0.0).to_numpy(float)
        vol = np.where(vol > 1e-12, vol, np.nan)
        vol = np.where(np.isnan(vol), np.nanmax(vol) if np.isfinite(vol).any() else 1.0, vol)
        if method == "inverse_vol":
            w = 1.0 / vol
            w = w / w.sum()
        else:
            cov = rets.cov().fillna(0.0).to_numpy(float)
            cov = cov + np.diag((1e-4 * vol) ** 2 + 1e-12)
            w = _erc(cov)
    if caps:
        cap_arr = np.array([min(max(caps.get(c, 1.0), 0.0), 1.0) for c in cols])
        w = _apply_caps(w, cap_arr)
    w = w / w.sum()
    return {c: float(x) for c, x in zip(cols, w, strict=True)}
