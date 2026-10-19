"""Purged walk-forward cross-validation.

Dates after ``min_train_days`` are cut into ``n_folds`` contiguous test blocks.
For fold ``j`` the training set is expanding history that

* ends ``purge_days`` before the test block (forward-return labels of the last
  training dates would otherwise overlap the test window), and
* excludes the ``embargo_days`` immediately following every *earlier* test block
  (serial correlation leaking from a test block into later training data).

The alpha builder is called per fold with ``(train_dates, test_dates)`` so models
can fit on train only; every test block is then backtested on its own.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from aqp.backtest.engine import BacktestOutput, resolve_window, run_backtest
from aqp.core.errors import BacktestError
from aqp.core.interfaces import WeightFn
from aqp.core.panel import PanelData
from aqp.core.schemas import BacktestConfig, FoldMetrics

AlphaBuilder = Callable[[pd.DatetimeIndex, pd.DatetimeIndex], pd.DataFrame]


@dataclass(frozen=True)
class Split:
    fold: int
    train: pd.DatetimeIndex
    test: pd.DatetimeIndex


def walk_forward_splits(
    dates: pd.DatetimeIndex,
    n_folds: int,
    embargo_days: int = 0,
    purge_days: int = 0,
    min_train_days: int = 120,
) -> list[Split]:
    n = len(dates)
    avail = n - min_train_days
    if n_folds < 1 or avail < n_folds:
        raise BacktestError(
            f"not enough dates ({n}) for {n_folds} folds with min_train_days={min_train_days}"
        )
    edges = min_train_days + np.round(np.linspace(0, avail, n_folds + 1)).astype(int)
    splits: list[Split] = []
    for j in range(n_folds):
        a, b = int(edges[j]), int(edges[j + 1])
        keep = np.ones(n, dtype=bool)
        keep[max(a - purge_days, 0) :] = False
        for i in range(j):  # embargo after each earlier test block
            keep[int(edges[i + 1]) : int(edges[i + 1]) + embargo_days] = False
        train = dates[keep]
        if len(train) == 0:
            raise BacktestError("purge/embargo removed the entire training set")
        splits.append(Split(j, train, dates[a:b]))
    return splits


def fold_dispersion(folds: list[FoldMetrics]) -> float | None:
    """Std of fold Sharpe ratios (None with fewer than 2 folds)."""
    if len(folds) < 2:
        return None
    return float(np.std([f.sharpe for f in folds], ddof=1))


def _fold_metrics(j: int, out: BacktestOutput) -> FoldMetrics:
    m = out.result.metrics
    idx = out.returns.index
    return FoldMetrics(
        fold=j,
        start=idx[0].date(),
        end=idx[-1].date(),
        sharpe=m.sharpe,
        ann_return=m.cagr,
        max_drawdown=m.max_drawdown,
    )


def run_walk_forward(
    alpha_builder: AlphaBuilder,
    panel: PanelData,
    config: BacktestConfig,
    strategy: str,
    weight_fn: WeightFn | None = None,
    *,
    min_train_days: int = 120,
) -> list[FoldMetrics]:
    """Backtest each test fold (cold start per fold; costs applied, holdout respected)."""
    win = resolve_window(config)
    dates = panel.dates
    wdates = dates[(dates >= win.start) & (dates <= win.end)]
    splits = walk_forward_splits(
        wdates, config.n_folds, config.embargo_days, config.embargo_days, min_train_days
    )
    folds: list[FoldMetrics] = []
    for sp in splits:
        alpha = alpha_builder(sp.train, sp.test)
        cfg = config.model_copy(
            update={"start": sp.test[0].date(), "end": sp.test[-1].date()}
        )
        out = run_backtest(alpha, panel, cfg, strategy=strategy, weight_fn=weight_fn)
        folds.append(_fold_metrics(sp.fold, out))
    return folds
