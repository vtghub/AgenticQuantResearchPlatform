"""Operator registry for the factor DSL.

Every operator is a pure function of wide frames (dates x symbols). Two families:

* cross-sectional (``cs``): act within each date across symbols. Inputs are first
  masked to the point-in-time universe so non-members never influence ranks/means.
* time-series (``ts``): act within each symbol using only rows ``<= t`` (rolling /
  positive shifts), computed on the full unmasked field. Look-ahead is impossible by
  construction because windows/lags are integer literals >= 1 and shifts are positive.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from aqp.core.panel import PanelData
from aqp.core.stats import cs_demean_by_group, cs_rank, cs_winsorize, cs_zscore

MAX_WINDOW = 756
MIN_WINDOW = 1

ParamKind = Literal["series", "window", "number"]
Category = Literal["cross-sectional", "time-series", "elementwise"]


@dataclass(frozen=True)
class Param:
    name: str
    kind: ParamKind
    default: float | None = None


def _no_lookback(_w: int) -> int:
    return 0


@dataclass(frozen=True)
class Op:
    name: str
    params: tuple[Param, ...]
    doc: str
    category: Category
    impl: Callable[..., pd.DataFrame]
    # extra rows of history needed given the (single) window-kind argument
    lookback: Callable[[int], int] = _no_lookback

    @property
    def signature(self) -> str:
        parts = []
        for p in self.params:
            if p.default is not None:
                d = int(p.default) if float(p.default).is_integer() else p.default
                parts.append(f"{p.name}={d}")
            else:
                parts.append(p.name)
        return f"{self.name}({', '.join(parts)})"

    @property
    def min_args(self) -> int:
        return sum(1 for p in self.params if p.default is None)


@dataclass(frozen=True)
class Context:
    panel: PanelData

    def mask(self, x: pd.DataFrame) -> pd.DataFrame:
        return self.panel.masked(x)


_REGISTRY: dict[str, Op] = {}


def get_registry() -> dict[str, Op]:
    return dict(_REGISTRY)


def _s(name: str = "x") -> Param:
    return Param(name, "series")


def _w(name: str = "window") -> Param:
    return Param(name, "window")


# ------------------------------------------------------------ cross-sectional
def _rank(c: Context, x: pd.DataFrame) -> pd.DataFrame:
    return cs_rank(c.mask(x))


def _zscore(c: Context, x: pd.DataFrame) -> pd.DataFrame:
    return cs_zscore(c.mask(x))


def _demean(c: Context, x: pd.DataFrame) -> pd.DataFrame:
    m = c.mask(x)
    return m.sub(m.mean(axis=1), axis=0)


def _winsorize(c: Context, x: pd.DataFrame, z: float) -> pd.DataFrame:
    return cs_winsorize(c.mask(x), z)


def _sector_neutral(c: Context, x: pd.DataFrame) -> pd.DataFrame:
    return cs_demean_by_group(c.mask(x), c.panel.sectors)


def _scale(c: Context, x: pd.DataFrame) -> pd.DataFrame:
    m = c.mask(x)
    return m.div(m.abs().sum(axis=1).replace(0.0, np.nan), axis=0)


# --------------------------------------------------------------- elementwise
def _sign(c: Context, x: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(np.sign(x), index=x.index, columns=x.columns)


def _abs(c: Context, x: pd.DataFrame) -> pd.DataFrame:
    return x.abs()


def _log(c: Context, x: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(np.log(x.where(x > 0)), index=x.index, columns=x.columns)


def _signed_sqrt(c: Context, x: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        np.sign(x) * np.sqrt(x.abs()), index=x.index, columns=x.columns
    )


def _clip(c: Context, x: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    return x.clip(lower=lo, upper=hi)


def _max(c: Context, x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(np.maximum(x, y), index=x.index, columns=x.columns)


def _min(c: Context, x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(np.minimum(x, y), index=x.index, columns=x.columns)


# --------------------------------------------------------------- time-series
def _ts_mean(c: Context, x: pd.DataFrame, w: int) -> pd.DataFrame:
    return x.rolling(w, min_periods=w).mean()


def _ts_std(c: Context, x: pd.DataFrame, w: int) -> pd.DataFrame:
    return x.rolling(w, min_periods=w).std()


def _ts_sum(c: Context, x: pd.DataFrame, w: int) -> pd.DataFrame:
    return x.rolling(w, min_periods=w).sum()


def _ts_min(c: Context, x: pd.DataFrame, w: int) -> pd.DataFrame:
    return x.rolling(w, min_periods=w).min()


def _ts_max(c: Context, x: pd.DataFrame, w: int) -> pd.DataFrame:
    return x.rolling(w, min_periods=w).max()


def _ts_rank(c: Context, x: pd.DataFrame, w: int) -> pd.DataFrame:
    """Fraction of the last ``w`` values <= the latest value (ties inclusive), in (0, 1]."""
    arr = x.to_numpy(dtype=float)
    t_len = arr.shape[0]
    out = np.full_like(arr, np.nan)
    if t_len >= w:
        win = np.lib.stride_tricks.sliding_window_view(arr, w, axis=0)  # (T-w+1, n, w)
        block = 64
        for i in range(0, win.shape[0], block):
            chunk = win[i : i + block]
            last = chunk[:, :, -1:]
            rk = (chunk <= last).sum(axis=2) / float(w)
            bad = np.isnan(chunk).any(axis=2)
            out[w - 1 + i : w - 1 + i + chunk.shape[0]] = np.where(bad, np.nan, rk)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _ts_zscore(c: Context, x: pd.DataFrame, w: int) -> pd.DataFrame:
    r = x.rolling(w, min_periods=w)
    return (x - r.mean()) / r.std().replace(0.0, np.nan)


def _delay(c: Context, x: pd.DataFrame, d: int) -> pd.DataFrame:
    return x.shift(d)


def _delta(c: Context, x: pd.DataFrame, d: int) -> pd.DataFrame:
    return x - x.shift(d)


def _pct_change(c: Context, x: pd.DataFrame, d: int) -> pd.DataFrame:
    prev = x.shift(d)
    return (x / prev.where(prev != 0)) - 1.0


def _ts_corr(c: Context, x: pd.DataFrame, y: pd.DataFrame, w: int) -> pd.DataFrame:
    return x.rolling(w, min_periods=w).corr(y)


def _ts_cov(c: Context, x: pd.DataFrame, y: pd.DataFrame, w: int) -> pd.DataFrame:
    return x.rolling(w, min_periods=w).cov(y)


def _ewm_mean(c: Context, x: pd.DataFrame, h: int) -> pd.DataFrame:
    return x.ewm(halflife=h, min_periods=h, adjust=False).mean()


def _ts_skew(c: Context, x: pd.DataFrame, w: int) -> pd.DataFrame:
    return x.rolling(w, min_periods=w).skew()


def _decay_linear(c: Context, x: pd.DataFrame, w: int) -> pd.DataFrame:
    """Linearly decay-weighted mean (latest obs weight w, oldest weight 1)."""
    arr = x.to_numpy(dtype=float)
    out = np.zeros_like(arr)
    for k in range(min(w, arr.shape[0])):
        out[k:] += (w - k) * arr[: arr.shape[0] - k]
    out[: w - 1] = np.nan
    out = out / (w * (w + 1) / 2.0)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _wlb(w: int) -> int:
    return w - 1


def _same(w: int) -> int:
    return w


def _ewm_lb(h: int) -> int:
    return 5 * h


_CS: Category = "cross-sectional"
_TS: Category = "time-series"
_EW: Category = "elementwise"

_OPS: tuple[Op, ...] = (
    Op("rank", (_s(),), "Cross-sectional percentile rank per date in (0, 1].", _CS, _rank),
    Op("zscore", (_s(),), "Cross-sectional z-score per date.", _CS, _zscore),
    Op("demean", (_s(),), "Subtract the cross-sectional mean per date.", _CS, _demean),
    Op("winsorize", (_s(), Param("z", "number", 3.0)),
       "Clip each date's cross-section at mean +/- z standard deviations.", _CS, _winsorize),
    Op("sector_neutral", (_s(),), "Subtract the per-date sector mean.", _CS, _sector_neutral),
    Op("scale", (_s(),), "Rescale each date so that sum(|x|) = 1.", _CS, _scale),
    Op("sign", (_s(),), "Sign of x (-1, 0, 1).", _EW, _sign),
    Op("abs", (_s(),), "Absolute value.", _EW, _abs),
    Op("log", (_s(),), "Natural log; NaN for non-positive values.", _EW, _log),
    Op("signed_sqrt", (_s(),), "sign(x) * sqrt(|x|); tames heavy tails.", _EW, _signed_sqrt),
    Op("clip", (_s(), Param("lo", "number"), Param("hi", "number")),
       "Clip x to the range [lo, hi] (numeric literals).", _EW, _clip),
    Op("max", (_s(), _s("y")), "Element-wise maximum of x and y.", _EW, _max),
    Op("min", (_s(), _s("y")), "Element-wise minimum of x and y.", _EW, _min),
    Op("ts_mean", (_s(), _w()), "Trailing mean over `window` days.", _TS, _ts_mean, _wlb),
    Op("ts_std", (_s(), _w()), "Trailing sample std over `window` days.", _TS, _ts_std, _wlb),
    Op("ts_sum", (_s(), _w()), "Trailing sum over `window` days.", _TS, _ts_sum, _wlb),
    Op("ts_min", (_s(), _w()), "Trailing minimum over `window` days.", _TS, _ts_min, _wlb),
    Op("ts_max", (_s(), _w()), "Trailing maximum over `window` days.", _TS, _ts_max, _wlb),
    Op("ts_rank", (_s(), _w()),
       "Percentile rank of today's value within the trailing window, in (0, 1].",
       _TS, _ts_rank, _wlb),
    Op("ts_zscore", (_s(), _w()), "(x - trailing mean) / trailing std over `window` days.",
       _TS, _ts_zscore, _wlb),
    Op("delay", (_s(), _w("d")), "Value of x from d days ago (d >= 1).", _TS, _delay, _same),
    Op("delta", (_s(), _w("d")), "x minus x from d days ago.", _TS, _delta, _same),
    Op("pct_change", (_s(), _w("d")), "x / x(d days ago) - 1.", _TS, _pct_change, _same),
    Op("ts_corr", (_s(), _s("y"), _w()), "Trailing Pearson correlation of x and y.",
       _TS, _ts_corr, _wlb),
    Op("ts_cov", (_s(), _s("y"), _w()), "Trailing covariance of x and y.", _TS, _ts_cov, _wlb),
    Op("ewm_mean", (_s(), _w("halflife")),
       "Exponentially weighted mean with the given half-life in days.",
       _TS, _ewm_mean, _ewm_lb),
    Op("ts_skew", (_s(), _w()), "Trailing sample skewness over `window` days (window >= 3).",
       _TS, _ts_skew, _wlb),
    Op("decay_linear", (_s(), _w()),
       "Linearly decay-weighted trailing mean (most recent day weighs most).",
       _TS, _decay_linear, _wlb),
)
for _op in _OPS:
    _REGISTRY[_op.name] = _op

BINARY_OPS = ("+", "-", "*", "/")
UNARY_OPS = ("-", "+")


def op_names() -> list[str]:
    return sorted(_REGISTRY)


def describe_operators() -> str:
    """Render the operator catalog as text suitable for an LLM prompt."""
    lines = [
        "Expression grammar: numeric literals, field names, + - * / (and unary - +), "
        "parentheses, and calls to the operators below. No other syntax is allowed.",
        f"Window/lag arguments must be integer literals in [{MIN_WINDOW}, {MAX_WINDOW}] "
        "(look-ahead is impossible: only past data is used).",
        "Higher factor value => higher expected return (put the sign in the expression).",
        "",
    ]
    for cat in ("cross-sectional", "elementwise", "time-series"):
        lines.append(f"[{cat}]")
        for name in op_names():
            op = _REGISTRY[name]
            if op.category == cat:
                lines.append(f"  {op.signature} -- {op.doc}")
        lines.append("")
    return "\n".join(lines).rstrip()
