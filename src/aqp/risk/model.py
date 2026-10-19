"""Statistical-fundamental factor risk model:  Sigma = B F B' + D  (annualised).

Factors: market (equal-weight universe return), sector factors (mean market-residual
return of the sector's members, exposure = membership dummy) and top-k PCA factors of
the remaining residuals. Everything is estimated from data **<= as_of** only
(point-in-time), with exponentially weighted moments so the model adapts to regimes.

Symbols are excluded when they are outside the as_of universe or have fewer than
``min_obs`` valid daily returns in the lookback window (documented: no imputation of
short histories; isolated missing returns inside the window are treated as 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from aqp.core.errors import DataError
from aqp.core.panel import PanelData

TRADING_DAYS = 252
MARKET = "MKT"
_MIN_SECTOR_NAMES = 3
_MIN_SYMBOLS = 8


@dataclass(frozen=True)
class RiskDecomposition:
    """Variance split of a portfolio (annualised variance units)."""

    total_var: float
    factor_var: float
    specific_var: float
    by_factor: pd.Series  # factor-level contributions, sums to factor_var

    @property
    def factor_share(self) -> float:
        return self.factor_var / self.total_var if self.total_var > 0 else 0.0


@dataclass(frozen=True)
class RiskModelSnapshot:
    """Point-in-time factor risk model. All covariances are annualised."""

    as_of: pd.Timestamp
    symbols: list[str]
    B: pd.DataFrame  # symbols x factors
    F: pd.DataFrame  # factors x factors (PSD)
    specific_var: pd.Series  # per-symbol annualised specific variance
    betas: pd.Series  # per-symbol beta vs the equal-weight market factor
    n_obs: int = 0
    _cache: dict[str, np.ndarray] = field(default_factory=dict, repr=False, compare=False)

    # ------------------------------------------------------------ helpers
    @property
    def factor_names(self) -> list[str]:
        return [str(c) for c in self.F.columns]

    def _w(self, w: pd.Series) -> pd.Series:
        """Align weights to the model universe; names outside it carry no modelled risk."""
        return w.reindex(self.symbols).fillna(0.0).astype(float)

    def factor_sqrt(self) -> np.ndarray:
        """Matrix S with F = S S' (eigen-based, robust to near-singular F)."""
        cached = self._cache.get("S")
        if cached is not None:
            return cached
        vals, vecs = np.linalg.eigh(self.F.to_numpy(float))
        s = np.asarray(vecs * np.sqrt(np.clip(vals, 0.0, None)))
        self._cache["S"] = s
        return s

    def cov(self) -> pd.DataFrame:
        """Dense annualised covariance; symmetric and PSD-checked."""
        b = self.B.to_numpy(float)
        sigma = b @ self.F.to_numpy(float) @ b.T + np.diag(self.specific_var.to_numpy(float))
        sigma = 0.5 * (sigma + sigma.T)
        if np.linalg.eigvalsh(sigma).min() < -1e-9 * max(1.0, float(np.abs(sigma).max())):
            raise DataError("risk model covariance is not positive semi-definite")
        return pd.DataFrame(sigma, index=self.symbols, columns=self.symbols)

    def factor_exposures(self, w: pd.Series) -> pd.Series:
        """Portfolio exposure to each factor (B'w)."""
        return pd.Series(self.B.to_numpy(float).T @ self._w(w).to_numpy(), index=self.B.columns)

    def portfolio_beta(self, w: pd.Series) -> float:
        return float(self.betas.to_numpy(float) @ self._w(w).to_numpy())

    def risk_decomposition(self, w: pd.Series) -> RiskDecomposition:
        wv = self._w(w).to_numpy()
        x = self.B.to_numpy(float).T @ wv
        fx = self.F.to_numpy(float) @ x
        by_factor = pd.Series(x * fx, index=self.B.columns)
        spec = float(np.sum(self.specific_var.to_numpy(float) * wv**2))
        factor = float(by_factor.sum())
        return RiskDecomposition(
            total_var=factor + spec, factor_var=factor, specific_var=spec, by_factor=by_factor
        )

    def portfolio_vol(self, w: pd.Series) -> float:
        """Annualised ex-ante volatility."""
        return float(np.sqrt(max(self.risk_decomposition(w).total_var, 0.0)))


def _ew_weights(n: int, halflife: float) -> np.ndarray:
    w = 0.5 ** ((n - 1 - np.arange(n)) / halflife)
    return np.asarray(w / w.sum())


def _ew_cov(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    xc = x - w @ x
    return np.asarray((xc * w[:, None]).T @ xc, dtype=float)


def estimate_risk_model(
    panel: PanelData,
    as_of: pd.Timestamp | str,
    *,
    lookback: int = 252,
    n_pca: int = 5,
    halflife: int = 126,
    min_obs: int = 126,
    shrinkage: float = 0.1,
    specific_shrink: float = 0.25,
) -> RiskModelSnapshot:
    """Estimate the factor risk model using only rows <= ``as_of``.

    ``shrinkage`` shrinks the factor covariance towards its diagonal (0 = none);
    ``specific_shrink`` is the weight on the sector-median specific variance
    (Bayesian shrinkage; specific variances are also floored at 25% of the median).
    """
    ts = pd.Timestamp(as_of)
    px = panel.field("adj_close").loc[:ts].iloc[-(lookback + 1) :]
    if len(px) < 3:
        raise DataError("not enough history to estimate a risk model")
    ret = px.pct_change(fill_method=None).iloc[1:]
    ret = ret.replace([np.inf, -np.inf], np.nan)
    uni = panel.universe.loc[:ts]
    in_uni = uni.iloc[-1].reindex(ret.columns).fillna(False).astype(bool)
    keep = in_uni & (ret.notna().sum() >= min_obs)
    symbols = [str(s) for s in ret.columns[keep.to_numpy()]]
    if len(symbols) < _MIN_SYMBOLS:
        raise DataError(
            f"only {len(symbols)} symbols have >= {min_obs} observations at {ts.date()}"
        )
    r_df = ret[symbols]
    t = len(r_df)
    w = _ew_weights(t, halflife)

    mkt = r_df.mean(axis=1).to_numpy(float)  # equal-weight universe return (NaN-safe)
    r = r_df.fillna(0.0).to_numpy(float)

    # --- market beta: EW time-series regression on the market factor
    mc = mkt - w @ mkt
    rc = r - w @ r
    var_m = float(w @ (mc * mc))
    beta = (w * mc) @ rc / var_m if var_m > 0 else np.ones(len(symbols))
    resid = rc - np.outer(mc, beta)

    # --- sector factors
    sec = panel.sectors.reindex(symbols).fillna("Unknown").astype(str)
    counts = sec.value_counts()
    sec_labels = [str(s) for s in counts.index[counts >= _MIN_SECTOR_NAMES]]
    sec_arr = sec.to_numpy()
    sec_f = np.zeros((t, len(sec_labels)))
    sec_b = np.zeros((len(symbols), len(sec_labels)))
    for j, lab in enumerate(sec_labels):
        mask = sec_arr == lab
        sec_b[mask, j] = 1.0
        sec_f[:, j] = resid[:, mask].mean(axis=1)
    resid = resid - sec_f @ sec_b.T

    # --- PCA factors on remaining residuals (EW-weighted SVD)
    k = int(max(0, min(n_pca, len(symbols) - 1, t - 1)))
    if k > 0:
        _, _, vt = np.linalg.svd(resid * np.sqrt(w)[:, None], full_matrices=False)
        v = vt[:k].T
        v = v * np.where(v.sum(axis=0) < 0, -1.0, 1.0)  # deterministic sign
        pca_f = resid @ v
        resid = resid - pca_f @ v.T
    else:
        v = np.zeros((len(symbols), 0))
        pca_f = np.zeros((t, 0))

    names = [MARKET, *[f"SEC:{s}" for s in sec_labels], *[f"PC{i + 1}" for i in range(k)]]
    b = np.hstack([beta[:, None], sec_b, v])
    f_ret = np.hstack([mkt[:, None], sec_f, pca_f])
    f_cov = _ew_cov(f_ret, w) * TRADING_DAYS
    f_cov = (1.0 - shrinkage) * f_cov + shrinkage * np.diag(np.diag(f_cov))
    vals, vecs = np.linalg.eigh(0.5 * (f_cov + f_cov.T))
    f_cov = (vecs * np.clip(vals, 1e-10, None)) @ vecs.T
    f_cov = 0.5 * (f_cov + f_cov.T)

    # --- specific variance: shrink to sector median, then floor
    d = pd.Series((w @ (resid * resid)) * TRADING_DAYS, index=symbols)
    med_all = float(d.median())
    sec_med = d.groupby(sec.to_numpy()).transform("median")
    d = (1.0 - specific_shrink) * d + specific_shrink * sec_med
    d = d.clip(lower=max(0.25 * med_all, 1e-8))

    return RiskModelSnapshot(
        as_of=ts,
        symbols=symbols,
        B=pd.DataFrame(b, index=symbols, columns=names),
        F=pd.DataFrame(f_cov, index=names, columns=names),
        specific_var=d,
        betas=pd.Series(beta, index=symbols, name="beta"),
        n_obs=t,
    )
