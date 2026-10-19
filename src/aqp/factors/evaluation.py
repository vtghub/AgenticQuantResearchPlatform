"""In-sample factor evaluation: rank IC, decay, quantile spreads, turnover, coverage.

Look-ahead discipline: factor values at ``t`` use only rows ``<= t`` (DSL guarantee);
returns come from ``panel.forward_returns`` which already skips day ``t+1``.
The first ``max_lookback`` rows are dropped as warm-up. Only universe members count.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from aqp.core.errors import DataError
from aqp.core.panel import PanelData
from aqp.core.schemas import FactorEvaluation, FactorSpec
from aqp.core.stats import annualise_sharpe, cs_rank, newey_west_tstat, rank_ic
from aqp.features.dsl import evaluate, validate

TRADING_DAYS = 252


class EvalThresholds(BaseModel):
    """Pass/fail gates for in-sample factor screening."""

    model_config = ConfigDict(frozen=True)

    min_coverage: float = 0.5
    min_ic_mean: float = 0.0  # strictly greater than
    min_tstat: float = 2.0


@dataclass(frozen=True)
class FactorEvaluationOutput:
    evaluation: FactorEvaluation
    ic_series: pd.Series  # per-date rank IC at `horizon`
    quantile_returns: pd.DataFrame  # dates x Q1..Qn daily forward 1d returns (gross)
    max_lookback: int = 0


def _safe(x: float) -> float:
    return float(x) if math.isfinite(x) else 0.0


def _quantiles(values: pd.DataFrame, n_q: int) -> pd.DataFrame:
    """Per-date quantile label 1..n_q (NaN where value missing or too few names)."""
    pct = cs_rank(values)
    q = (pct * n_q).apply(np.ceil).clip(1, n_q)
    enough = values.notna().sum(axis=1) >= max(n_q, 2)
    return q.where(enough, np.nan)


def evaluate_factor(
    spec: FactorSpec,
    panel: PanelData,
    *,
    horizon: int = 1,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    decay_horizons: tuple[int, ...] = (1, 5, 10, 21),
    n_quantiles: int = 5,
    thresholds: EvalThresholds | None = None,
) -> FactorEvaluationOutput:
    thresholds = thresholds or EvalThresholds()
    info = validate(spec.expression, panel.available_fields)
    values = evaluate(spec.expression, panel)

    # window: drop warm-up rows, then apply user start/end
    keep = pd.Series(False, index=panel.dates)
    keep.iloc[info.max_lookback :] = True
    if start is not None:
        keep &= panel.dates >= pd.Timestamp(start)
    if end is not None:
        keep &= panel.dates <= pd.Timestamp(end)
    rows = panel.dates[keep.to_numpy()]
    if len(rows) == 0:
        raise DataError(
            f"No evaluation dates for '{spec.name}' after warm-up of {info.max_lookback} rows "
            f"and start/end filters."
        )
    f = values.loc[rows]
    uni = panel.universe.loc[rows]

    notes: list[str] = []
    n_uni = uni.sum(axis=1)
    cov = (f.notna() & uni).sum(axis=1) / n_uni.replace(0, np.nan)
    avg_cov = _safe(float(cov.mean()))

    fwd = panel.forward_returns(horizon).loc[rows]
    ic = rank_ic(f, fwd)
    if ic.empty:
        notes.append("No valid IC observations (too few overlapping factor/return values).")
    ic_mean = _safe(float(ic.mean())) if len(ic) else 0.0
    ic_std = _safe(float(ic.std())) if len(ic) > 1 else 0.0
    icir = ic_mean / ic_std if ic_std > 0 else 0.0
    n = len(ic)
    default_lags = int(np.floor(4 * (max(n, 1) / 100.0) ** (2.0 / 9.0)))
    # overlapping h-day returns induce MA(h-1) autocorrelation in the IC series
    tstat = _safe(newey_west_tstat(ic, lags=max(default_lags, horizon - 1))) if n >= 3 else 0.0
    hit = _safe(float((ic > 0).mean())) if n else 0.0

    decay: dict[int, float] = {}
    for h in decay_horizons:
        ic_h = rank_ic(f, panel.forward_returns(h).loc[rows])
        decay[int(h)] = _safe(float(ic_h.mean())) if len(ic_h) else 0.0

    # quantile portfolios: equal weight within quantile, daily 1d forward returns
    fwd1 = panel.forward_returns(1).loc[rows]
    q = _quantiles(f, n_quantiles)
    qret = pd.DataFrame(
        {f"Q{k}": fwd1.where(q == k).mean(axis=1) for k in range(1, n_quantiles + 1)}
    )
    qann = [_safe(float(qret[c].mean()) * TRADING_DAYS) for c in qret.columns]
    ls = (qret[f"Q{n_quantiles}"] - qret["Q1"]).dropna()
    ls_sharpe = _safe(annualise_sharpe(ls, TRADING_DAYS))

    top = (q == n_quantiles).astype(float)
    w = top.div(top.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    turn = 0.5 * w.diff().abs().sum(axis=1).iloc[1:]
    valid_turn = turn[(top.sum(axis=1).iloc[1:] > 0) & (top.sum(axis=1).shift(1).iloc[1:] > 0)]
    turnover = _safe(float(valid_turn.mean())) if len(valid_turn) else 0.0

    passed = True
    if avg_cov < thresholds.min_coverage:
        passed = False
        notes.append(f"Coverage {avg_cov:.2f} < {thresholds.min_coverage:.2f}.")
    if not ic_mean > thresholds.min_ic_mean:
        passed = False
        notes.append(f"Mean rank IC {ic_mean:.4f} is not > {thresholds.min_ic_mean:.4f}.")
    if not tstat >= thresholds.min_tstat:
        passed = False
        notes.append(f"Newey-West t-stat {tstat:.2f} < {thresholds.min_tstat:.2f}.")
    if passed:
        notes.append("Passed in-sample screening; still requires critic review and holdout.")

    evaluation = FactorEvaluation(
        factor_name=spec.name,
        expression_hash=spec.expression_hash,
        start=rows[0].date(),
        end=rows[-1].date(),
        horizon_days=horizon,
        n_dates=n,
        avg_coverage=avg_cov,
        ic_mean=ic_mean,
        ic_std=ic_std,
        icir=_safe(icir),
        ic_tstat_nw=tstat,
        ic_hit_rate=hit,
        ic_decay=decay,
        quantile_returns=qann,
        long_short_sharpe=ls_sharpe,
        turnover=turnover,
        passed=passed,
        notes=notes,
    )
    return FactorEvaluationOutput(evaluation, ic, qret, info.max_lookback)
