"""Price data quality checks. Pure functions: no LLM / decision calls here.

Extreme jumps are only *flagged* (warning). Whether a jump is a data error
(bad tick, unadjusted split) or real is a judgement call exposed through
``jump_candidates`` as context for the ``data.price_jump_is_error`` decision.
Note that next-day reversal uses t+1 data: that is legitimate for cleaning
historical data, and must never feed a trading signal.
"""

from __future__ import annotations

from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from aqp.core.logging import get_logger

log = get_logger(__name__)

Severity = Literal["info", "warning", "error"]
_PX = ["open", "high", "low", "close", "adj_close"]


class QualityIssue(BaseModel):
    symbol: str
    date: str | None = None
    check: str
    value: float | None = None
    detail: str = ""
    severity: Severity = "warning"


class QualityReport(BaseModel):
    passed: bool
    n_rows: int
    issues: list[QualityIssue] = Field(default_factory=list)
    summary: dict[str, int] = Field(default_factory=dict)
    n_dropped: int = 0  # rows rejected by the quality gate (never stored)
    dropped: dict[str, int] = Field(default_factory=dict)  # hard-issue check -> rows dropped


def _d(ts: Any) -> str:
    return str(pd.Timestamp(ts).date())


def _rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(k): v for k, v in rec.items()} for rec in df.to_dict("records")]


def _at(frame: pd.DataFrame, dt: Any, sym: Any) -> float:
    return float(cast(Any, frame.at[dt, sym]))


def _num(x: float) -> float | None:
    return None if x is None or not np.isfinite(x) else float(x)


def _wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    w = df.drop_duplicates(["date", "symbol"], keep="last").pivot(
        index="date", columns="symbol", values=col
    )
    return w.sort_index().astype(float)


def _robust_z(ret: pd.DataFrame) -> pd.DataFrame:
    med = ret.median()
    mad = (ret - med).abs().median() * 1.4826
    mad = mad.clip(lower=1e-4)  # avoid dividing by ~0 on flat series
    return (ret - med) / mad


def run_price_checks(
    prices_long: pd.DataFrame,
    max_abs_ret: float = 0.25,
    max_robust_z: float = 8.0,
    stale_run: int = 5,
    nan_rate_warn: float = 0.05,
) -> QualityReport:
    issues: list[QualityIssue] = []
    n = len(prices_long)
    if n == 0:
        return QualityReport(passed=True, n_rows=0, issues=[], summary={})
    df = prices_long

    # duplicates
    dup = df[df.duplicated(["date", "symbol"], keep=False)]
    for (sym, dt), g in dup.groupby(["symbol", "date"]):
        issues.append(QualityIssue(symbol=str(sym), date=_d(dt), check="duplicate_rows",
                                   value=float(len(g)), severity="error",
                                   detail="duplicate (date, symbol)"))
    df = df.drop_duplicates(["date", "symbol"], keep="last")

    # non-positive prices
    for col in _PX:
        bad = df[df[col] <= 0]
        for r in _rows(bad):
            issues.append(QualityIssue(symbol=str(r["symbol"]), date=_d(r["date"]),
                                       check="non_positive_price", value=float(r[col]),
                                       severity="error", detail=f"{col} <= 0"))

    # OHLC consistency (tolerance for rounding)
    tol = 1e-4
    hl = df[df["high"] < df["low"] * (1 - tol)]
    for r in _rows(hl):
        issues.append(QualityIssue(symbol=str(r["symbol"]), date=_d(r["date"]), check="high_lt_low",
                                   value=float(r["high"] - r["low"]), severity="error",
                                   detail="high < low"))
    out = df[(df["close"] > df["high"] * (1 + tol)) | (df["close"] < df["low"] * (1 - tol))]
    for r in _rows(out):
        issues.append(QualityIssue(symbol=str(r["symbol"]), date=_d(r["date"]),
                                   check="close_outside_range", value=float(r["close"]),
                                   severity="error", detail="close outside [low, high]"))

    # NaN rate per symbol
    nan_rate: pd.Series = df[_PX].isna().any(axis=1).groupby(df["symbol"]).mean()
    for sym, rate in nan_rate[nan_rate.gt(nan_rate_warn)].items():
        issues.append(QualityIssue(symbol=str(sym), check="nan_rate", value=float(rate),
                                   severity="warning", detail=f"{rate:.1%} rows with NaN prices"))

    close = _wide(df, "close")
    adj = _wide(df, "adj_close")

    # stale prices: >= stale_run identical consecutive closes
    same = close.diff().eq(0.0)
    run = same.astype(int).copy()
    for sym in run.columns:
        s = same[sym]
        grp = (~s).cumsum()
        run[sym] = s.groupby(grp).cumsum()
    stale = run.max() + 1  # identical closes in the longest run
    for sym, length in stale[stale >= stale_run].items():
        end_date = run[sym].idxmax()
        issues.append(QualityIssue(symbol=str(sym), date=_d(end_date), check="stale_price",
                                   value=float(length), severity="warning",
                                   detail=f"{int(length)} identical consecutive closes"))

    # extreme jumps
    ret = adj.pct_change(fill_method=None)
    z = _robust_z(ret)
    flag = (ret.abs() > max_abs_ret) | ((z.abs() > max_robust_z) & (ret.abs() > 0.05))
    st = flag.stack()
    for dt, sym in cast(Any, st[st.to_numpy(dtype=bool)].index):
        issues.append(QualityIssue(symbol=str(sym), date=_d(dt), check="extreme_jump",
                                   value=_num(float(_at(ret, dt, sym))), severity="warning",
                                   detail=f"ret={_at(ret, dt, sym):.3f} z={_at(z, dt, sym):.1f}"))

    summary: dict[str, int] = {}
    for i in issues:
        summary[i.check] = summary.get(i.check, 0) + 1
    passed = not any(i.severity == "error" for i in issues)
    return QualityReport(passed=passed, n_rows=n, issues=issues, summary=summary)


def quality_gate(prices_long: pd.DataFrame) -> tuple[pd.DataFrame, QualityReport]:
    """Drop rows with HARD issues and return ``(clean_rows, report)``.

    Hard: duplicate (date, symbol) (last kept), non-positive prices, high < low, close
    outside [low, high]. Warnings (jumps, stale runs, NaN rate) are evaluated on the clean
    rows and kept in the report; those rows are stored. ``report.passed`` is False when any
    hard issue was found (and dropped).
    """
    if prices_long.empty:
        return prices_long, run_price_checks(prices_long)
    raw = run_price_checks(prices_long)
    df = prices_long.drop_duplicates(["date", "symbol"], keep="last")
    tol = 1e-4
    masks = {
        "non_positive_price": (df[_PX] <= 0).any(axis=1),
        "high_lt_low": df["high"] < df["low"] * (1 - tol),
        "close_outside_range": (df["close"] > df["high"] * (1 + tol))
        | (df["close"] < df["low"] * (1 - tol)),
    }
    bad = pd.Series(False, index=df.index)
    dropped = {"duplicate_rows": len(prices_long) - len(df)}
    for name, m in masks.items():  # each row is attributed to the first check it fails
        dropped[name] = int((m & ~bad).sum())
        bad |= m
    clean = df[~bad]
    dropped = {k: v for k, v in dropped.items() if v}
    soft = run_price_checks(clean)
    issues = [i for i in raw.issues if i.severity == "error"] + [
        i for i in soft.issues if i.severity != "error"
    ]
    summary: dict[str, int] = {}
    for i in issues:
        summary[i.check] = summary.get(i.check, 0) + 1
    n_dropped = len(prices_long) - len(clean)
    if n_dropped:
        log.warning("quality.rows_dropped", n_dropped=n_dropped, **dropped)
    report = QualityReport(
        passed=raw.passed, n_rows=len(prices_long), issues=issues, summary=summary,
        n_dropped=n_dropped, dropped=dropped,
    )
    return clean.reset_index(drop=True), report


def jump_candidates(
    prices_long: pd.DataFrame, max_abs_ret: float = 0.25, max_robust_z: float = 8.0
) -> list[dict[str, Any]]:
    """JSON-serialisable context for each extreme jump (decision: data.price_jump_is_error).

    Fields: symbol, date, ret, robust_z, volume_ratio (vs trailing 20d median),
    next_ret, reversal_frac (share of the jump undone next day; ~1 => likely bad tick),
    close_adj_ratio_change (!=0 suggests a split/dividend adjustment artefact),
    prev_close, close, hl_range.
    """
    if prices_long.empty:
        return []
    df = prices_long.drop_duplicates(["date", "symbol"], keep="last")
    adj = _wide(df, "adj_close")
    close = _wide(df, "close")
    vol = _wide(df, "volume")
    high = _wide(df, "high")
    low = _wide(df, "low")
    ret = adj.pct_change(fill_method=None)
    z = _robust_z(ret)
    flag = (ret.abs() > max_abs_ret) | ((z.abs() > max_robust_z) & (ret.abs() > 0.05))
    vol_med = vol.shift(1).rolling(20, min_periods=5).median()
    vratio = vol / vol_med.replace(0.0, np.nan)
    nxt = ret.shift(-1)
    ratio = close / adj
    ratio_chg = ratio / ratio.shift(1) - 1.0
    prev_close = close.shift(1)
    hl = (high - low) / close
    out: list[dict[str, Any]] = []
    st = flag.stack()
    for dt, sym in cast(Any, st[st.to_numpy(dtype=bool)].index):
        r = float(_at(ret, dt, sym))
        nr = float(_at(nxt, dt, sym)) if np.isfinite(_at(nxt, dt, sym)) else float("nan")
        rev = -nr / r if np.isfinite(nr) and r != 0 else float("nan")
        out.append(
            {
                "symbol": str(sym),
                "date": _d(dt),
                "ret": _num(r),
                "robust_z": _num(float(_at(z, dt, sym))),
                "volume_ratio": _num(float(_at(vratio, dt, sym))),
                "next_ret": _num(nr),
                "reversal_frac": _num(rev),
                "close_adj_ratio_change": _num(float(_at(ratio_chg, dt, sym))),
                "prev_close": _num(float(_at(prev_close, dt, sym))),
                "close": _num(float(_at(close, dt, sym))),
                "hl_range": _num(float(_at(hl, dt, sym))),
            }
        )
    return out
