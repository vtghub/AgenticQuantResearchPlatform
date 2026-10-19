"""Golden regression: fixed-seed synthetic run must reproduce stored metrics.

If this fails after an intentional change to timing/cost/construction semantics,
re-derive the values, review the diff in behaviour, then update EXPECTED.
"""

from __future__ import annotations

import pytest

from aqp.backtest import run_backtest
from aqp.core.schemas import BacktestConfig, SignalSpec
from aqp.signals import build_signal
from aqp.testing.synthetic import SyntheticSpec, make_panel

EXPECTED = {
    "n_days": 497,
    "total_return": 0.3940607448067588,
    "cagr": 0.1834690842909028,
    "ann_vol": 0.05899616255780459,
    "sharpe": 2.885656626325015,
    "max_drawdown": -0.04136444974858966,
    "avg_turnover": 0.6233100951676229,
    "avg_gross": 0.9986321242367597,
    "total_cost_bps": 1496.8223970806498,
}


def test_golden_backtest() -> None:
    p = make_panel(SyntheticSpec(n_symbols=50, n_days=500, seed=11))
    factors = {"value": p.field("book_to_market"), "rev": -p.field("adj_close").pct_change(5)}
    alpha = build_signal(SignalSpec(name="gold", factors=["value", "rev"]), factors, p).alpha
    cfg = BacktestConfig(start=p.dates[0].date(), end=p.dates[-1].date(), rebalance="W")
    m = run_backtest(alpha, p, cfg, strategy="gold").result.metrics
    got = m.model_dump()
    for key, want in EXPECTED.items():
        assert got[key] == pytest.approx(want, rel=1e-6, abs=1e-9), key
