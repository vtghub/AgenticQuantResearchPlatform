"""High-level runner: engine + walk-forward folds + PSR/DSR + trial recording."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aqp.backtest.cv import AlphaBuilder, fold_dispersion, run_walk_forward
from aqp.backtest.engine import BacktestOutput, run_backtest
from aqp.backtest.metrics import deflated_sharpe_ratio, probabilistic_sharpe_ratio
from aqp.backtest.trial_registry import TrialRegistry
from aqp.core.errors import BacktestError
from aqp.core.interfaces import WeightFn
from aqp.core.logging import get_logger
from aqp.core.panel import PanelData
from aqp.core.schemas import BacktestConfig

log = get_logger(__name__)


MIN_EMPIRICAL_TRIALS = 10


class BacktestRunner:
    def __init__(self, registry: TrialRegistry) -> None:
        self.registry = registry

    def run(  # noqa: PLR0917
        self,
        alpha: pd.DataFrame,
        panel: PanelData,
        config: BacktestConfig,
        strategy: str,
        family: str,
        weight_fn: WeightFn | None = None,
        *,
        alpha_builder: AlphaBuilder | None = None,
        min_train_days: int = 120,
    ) -> BacktestOutput:
        """Full evaluation of one research trial.

        ``alpha_builder`` lets callers refit the signal per fold; by default the given
        (already causal) alpha is simply sliced per test fold. The trial counts toward
        the family's ``n_trials`` *including this one* when deflating the Sharpe.
        """
        out = run_backtest(alpha, panel, config, strategy=strategy, weight_fn=weight_fn)
        res = out.result
        builder = alpha_builder or (lambda _train, _test: alpha)
        try:
            folds = run_walk_forward(
                builder, panel, config, strategy, weight_fn, min_train_days=min_train_days
            )
            res.folds = folds
            res.fold_sharpe_std = fold_dispersion(folds)
        except BacktestError as exc:
            res.notes.append(f"walk-forward skipped: {exc}")
        # Multiple testing: N counts *every* hypothesis examined in the family (factor
        # screens + backtests). The null dispersion of Sharpe across trials is estimated
        # empirically only from >= MIN_EMPIRICAL comparable backtests; otherwise we use
        # the theoretical std of an annualised Sharpe under the null, sqrt(252 / T).
        # Empirical dispersion over heterogeneous trials (gross factor screens with real
        # signal vs one net strategy) overstates "luck" and over-deflates.
        n_trials = self.registry.n_trials(family) + 1
        comparable = [*self.registry.sharpes(family, kind="backtest"), res.metrics.sharpe]
        if len(comparable) >= MIN_EMPIRICAL_TRIALS:
            sr_std = float(np.std(comparable, ddof=1))
        else:
            sr_std = float(np.sqrt(252.0 / max(res.metrics.n_days, 2)))
        res.n_trials = n_trials
        psr = probabilistic_sharpe_ratio(out.returns)
        dsr = deflated_sharpe_ratio(out.returns, n_trials, sr_std)
        res.probabilistic_sharpe = None if np.isnan(psr) else psr
        res.deflated_sharpe = None if np.isnan(dsr) else dsr
        self.registry.record(res, family)
        log.info("trial_recorded", family=family, strategy=strategy, n_trials=n_trials)
        return out
