from __future__ import annotations

from aqp.backtest.runner import MIN_EMPIRICAL_TRIALS, BacktestRunner
from aqp.backtest.trial_registry import TrialRegistry
from aqp.core.db import make_engine
from aqp.core.schemas import BacktestConfig
from aqp.core.stats import cs_zscore
from aqp.testing.synthetic import SyntheticSpec, make_panel


def test_screens_count_as_trials_and_deflate(tmp_path) -> None:
    reg = TrialRegistry(make_engine(f"sqlite:///{tmp_path / 't.sqlite'}"))
    panel = make_panel(SyntheticSpec(n_symbols=30, n_days=300))
    alpha = cs_zscore(-panel.field("adj_close").pct_change(5))
    cfg = BacktestConfig(start=panel.dates[0].date(), end=panel.dates[-1].date(), n_folds=2)

    first = BacktestRunner(reg).run(alpha, panel, cfg, strategy="s", family="fam").result
    assert first.n_trials == 1
    for i in range(20):  # twenty factor screens looked at in the same family
        reg.record_screen("fam", f"f{i}", sharpe=0.1 * i, n_obs=250)
    second = BacktestRunner(reg).run(alpha, panel, cfg, strategy="s", family="fam").result
    assert second.n_trials == 1 + 20 + 1
    assert second.deflated_sharpe is not None and first.deflated_sharpe is not None
    assert second.deflated_sharpe < first.deflated_sharpe  # more looks => more deflation
    assert len(reg.sharpes("fam", kind="screen")) == 20
    assert len(reg.sharpes("fam", kind="backtest")) == 2 < MIN_EMPIRICAL_TRIALS
