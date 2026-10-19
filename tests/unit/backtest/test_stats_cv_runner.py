"""Metrics (PSR/DSR), purged walk-forward, trial registry and runner."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from aqp.backtest import (
    BacktestRunner,
    TrialRegistry,
    compute_metrics,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    fold_dispersion,
    probabilistic_sharpe_ratio,
    run_walk_forward,
    walk_forward_splits,
)
from aqp.core.db import make_engine
from aqp.core.schemas import BacktestConfig
from aqp.core.stats import cs_zscore
from aqp.testing.synthetic import SyntheticSpec, make_panel


def _rets(mean: float = 0.0008, n: int = 500, seed: int = 1) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mean, 0.01, n), index=pd.bdate_range("2020-01-01", periods=n))


def test_psr_known_value() -> None:
    r = _rets()
    sr = r.mean() / r.std(ddof=1)
    skew = sps.skew(r, bias=False)
    kurt = sps.kurtosis(r, fisher=False, bias=False)
    z = sr * math.sqrt(len(r) - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    assert probabilistic_sharpe_ratio(r) == pytest.approx(sps.norm.cdf(z))
    # Gaussian approximation: PSR ~ Phi(SR sqrt(n-1) / sqrt(1 + SR^2/2))
    gauss = sps.norm.cdf(sr * math.sqrt(len(r) - 1) / math.sqrt(1 + sr**2 / 2))
    assert probabilistic_sharpe_ratio(r) == pytest.approx(gauss, abs=0.02)
    assert probabilistic_sharpe_ratio(_rets(mean=0.0, seed=5)) < 0.99
    # a higher benchmark lowers PSR
    assert probabilistic_sharpe_ratio(r, sr_benchmark=2.0) < probabilistic_sharpe_ratio(r)


def test_expected_max_sharpe_known_value() -> None:
    assert expected_max_sharpe(10, 1.0) == pytest.approx(1.575, abs=0.01)
    assert expected_max_sharpe(1, 1.0) == 0.0


def test_dsr_decreases_with_trials() -> None:
    r = _rets()
    d = [deflated_sharpe_ratio(r, n, 0.5) for n in (1, 5, 50, 500)]
    assert d[0] == pytest.approx(probabilistic_sharpe_ratio(r))
    assert all(a > b for a, b in itertools.pairwise(d))


def test_compute_metrics_basic() -> None:
    r = _rets()
    w = pd.DataFrame({"a": 0.5, "b": -0.5}, index=r.index)
    m = compute_metrics(r, pd.Series([0.2, 0.3]), w, pd.Series(0.0001, index=r.index), 1e6)
    assert m.n_days == len(r) and m.avg_gross == pytest.approx(1.0) and m.avg_net == 0.0
    assert m.avg_turnover == pytest.approx(0.25) and m.total_cost_bps > 0
    assert m.max_drawdown < 0 and m.sharpe == pytest.approx(r.mean() / r.std() * math.sqrt(252))


def test_walk_forward_splits_purge_embargo() -> None:
    dates = pd.bdate_range("2020-01-01", periods=600)
    splits = walk_forward_splits(dates, 5, embargo_days=5, purge_days=7, min_train_days=100)
    assert len(splits) == 5
    prev_end = None
    for j, sp in enumerate(splits):
        assert not set(sp.train) & set(sp.test)
        assert sp.train.max() < dates[dates.get_loc(sp.test[0]) - 7 + 0]  # purge gap
        assert len(sp.train) >= 90
        if prev_end is not None:  # contiguous, non-overlapping test blocks
            assert dates.get_loc(sp.test[0]) == dates.get_loc(prev_end) + 1
        prev_end = sp.test[-1]
        for i in range(j):  # embargo after earlier test blocks
            end = dates.get_loc(splits[i].test[-1])
            emb = dates[end + 1 : end + 6]
            assert not set(emb) & set(sp.train)
    assert splits[-1].test[-1] == dates[-1]
    all_test = [d for sp in splits for d in sp.test]
    assert len(all_test) == len(set(all_test)) == 500


def test_registry_runner_and_walk_forward(tmp_path: Path) -> None:
    panel = make_panel(SyntheticSpec(n_symbols=30, n_days=450))
    alpha = cs_zscore(panel.masked(panel.field("book_to_market"))) + cs_zscore(
        panel.masked(-panel.field("adj_close").pct_change(5))
    )
    cfg = BacktestConfig(start=panel.dates[0].date(), end=panel.dates[-1].date(),
                         rebalance="W", n_folds=3)
    reg = TrialRegistry(make_engine(f"sqlite:///{tmp_path / 'trials.db'}"))
    runner = BacktestRunner(reg)
    assert reg.n_trials("fam") == 0 and reg.sharpe_std("fam") == 0.0
    o1 = runner.run(alpha, panel, cfg, "s1", "fam")
    assert o1.result.n_trials == 1 and len(o1.result.folds) == 3
    assert o1.result.fold_sharpe_std is not None
    assert o1.result.deflated_sharpe == pytest.approx(o1.result.probabilistic_sharpe)
    noise = panel.field("noise_field")
    o2 = runner.run(noise, panel, cfg, "s2", "fam")
    o3 = runner.run(-noise, panel, cfg, "s3", "fam")
    assert reg.n_trials("fam") == 3 and o3.result.n_trials == 3
    assert reg.n_trials("other") == 0
    assert reg.sharpe_std("fam") > 0
    assert o3.result.deflated_sharpe is not None and o3.result.probabilistic_sharpe is not None
    assert o3.result.deflated_sharpe < o3.result.probabilistic_sharpe
    assert o2.result.run_id != o1.result.run_id

    folds = run_walk_forward(lambda _tr, _te: alpha, panel, cfg, "s1", min_train_days=100)
    assert folds[0].start > panel.dates[99].date()
    assert fold_dispersion(folds) == pytest.approx(float(np.std([f.sharpe for f in folds],
                                                              ddof=1)))
