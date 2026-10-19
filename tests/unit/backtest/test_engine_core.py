"""Engine tests: timing/leakage, hand examples, costs, holdout, construction."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from aqp.backtest import construct_weights, rebalance_dates, run_backtest
from aqp.backtest.costs import borrow_cost_rows, daily_borrow_cost, one_way_turnover, trade_cost
from aqp.core.errors import BacktestError, HoldoutLockedError
from aqp.core.panel import PanelData
from aqp.core.schemas import BacktestConfig
from aqp.core.stats import cs_zscore
from aqp.testing.synthetic import SyntheticSpec, make_panel


@pytest.fixture(scope="module")
def panel() -> PanelData:
    return make_panel(SyntheticSpec(n_symbols=60, n_days=600))


def _cfg(panel: PanelData, **kw: object) -> BacktestConfig:
    base: dict[str, object] = {
        "start": panel.dates[0].date(),
        "end": panel.dates[-1].date(),
        "rebalance": "D",
    }
    base.update(kw)
    return BacktestConfig(**base)  # type: ignore[arg-type]


def _planted_alpha(panel: PanelData) -> pd.DataFrame:
    btm = cs_zscore(panel.masked(panel.field("book_to_market")))
    rev = cs_zscore(panel.masked(-panel.field("adj_close").pct_change(5)))
    return btm + rev


def _hand_panel(universe_drop_d: bool = False) -> tuple[PanelData, pd.DataFrame]:
    dates = pd.bdate_range("2024-01-01", periods=15)  # Monday Jan 1 ...
    a = np.full(15, 100.0)
    a[6:] = 110.0
    px = pd.DataFrame({"A": a, "B": 50.0, "C": 20.0, "D": 10.0}, index=dates)
    univ = pd.DataFrame(True, index=dates, columns=px.columns)
    if universe_drop_d:
        univ.loc[dates[5]:, "D"] = False
    panel = PanelData(fields={"adj_close": px}, universe=univ)
    alpha = pd.DataFrame(
        {"A": 1.0, "B": 0.0, "C": -1.0, "D": 2.0 if universe_drop_d else np.nan}, index=dates
    )
    return panel, alpha


# ------------------------------------------------------------------ economics
def test_planted_alpha_net_sharpe(panel: PanelData) -> None:
    out = run_backtest(_planted_alpha(panel), panel, _cfg(panel), strategy="planted")
    assert out.result.metrics.sharpe > 1.0
    assert out.returns.sum() < out.gross_returns.sum()  # costs always applied


def test_noise_has_no_edge_and_costs_bite(panel: PanelData) -> None:
    alpha = panel.field("noise_field")
    out = run_backtest(alpha, panel, _cfg(panel, rebalance="W"), strategy="noise")
    assert abs(out.result.metrics.sharpe) < 1.5
    assert out.returns.sum() < out.gross_returns.sum()


def test_costs_monotonic_in_cost_bps(panel: PanelData) -> None:
    alpha = _planted_alpha(panel)
    totals = []
    for bps in (0.0, 5.0, 25.0):
        out = run_backtest(alpha, panel, _cfg(panel, cost_bps=bps, slippage_bps=0.0),
                           strategy="c")
        totals.append(out.result.metrics.total_return)
    assert totals[0] > totals[1] > totals[2]


# ------------------------------------------------------------- timing/leakage
def test_lag_alignment_and_no_leakage() -> None:
    panel = make_panel(SyntheticSpec(n_symbols=40, n_days=400, alpha_value=0.0,
                                     alpha_reversal=0.0, churn=False, seed=3))
    ret = panel.field("ret_1d")
    for lag in (1, 2):
        cfg = _cfg(panel, cost_bps=0.0, slippage_bps=0.0, borrow_bps_annual=0.0,
                   execution_lag_days=lag)
        # alpha[t] = return realised on t+lag+1 is exactly what weights set at t earn.
        exact = run_backtest(ret.shift(-(lag + 1)), panel, cfg, strategy="x")
        assert exact.result.metrics.sharpe > 10
        # Anything realised by the close of the trade date (t+lag) is unexploitable.
        for shift in range(0, lag + 1):
            leak = run_backtest(ret.shift(-shift), panel, cfg, strategy="leak")
            assert abs(leak.result.metrics.sharpe) < 2.5, (lag, shift)


def test_lag_zero_is_rejected() -> None:
    with pytest.raises(ValueError):
        BacktestConfig(start=date(2020, 1, 1), end=date(2021, 1, 1), execution_lag_days=0)


# --------------------------------------------------------------- hand examples
def test_turnover_costs_and_drift_hand_example() -> None:
    panel, alpha = _hand_panel()
    alpha = alpha.drop(columns="D")
    panel = panel.select(["A", "B", "C"])
    cfg = BacktestConfig(
        start=date(2024, 1, 1), end=date(2024, 1, 19), rebalance="W", quantile=0.34,
        cost_bps=10.0, slippage_bps=0.0, borrow_bps_annual=0.0,
    )
    out = run_backtest(alpha, panel, cfg, strategy="hand")
    d = panel.dates
    # Fridays Jan 5 (idx 4) and Jan 12 (idx 9), executed at idx 5 and 10.
    assert list(out.turnover.index) == [d[5], d[10]]
    assert out.turnover.iloc[0] == pytest.approx(0.5)  # sum|dw| = 1, one-way 0.5
    assert out.costs[d[5]] == pytest.approx(10e-4 * 1.0)
    assert out.gross_returns[d[6]] == pytest.approx(0.05)  # A +10% on a 0.5 weight
    assert out.weights.loc[d[6], "A"] == pytest.approx(0.5 * 1.1 / 1.05)
    assert out.weights.loc[d[6], "C"] == pytest.approx(-0.5 / 1.05)
    assert out.weights.loc[d[6], "B"] == 0.0
    wa, wc = 0.5 * 1.1 / 1.05, -0.5 / 1.05
    assert out.turnover.iloc[1] == pytest.approx(0.5 * (abs(0.5 - wa) + abs(-0.5 - wc)))
    assert out.costs[d[10]] == pytest.approx(10e-4 * (abs(0.5 - wa) + abs(-0.5 - wc)))
    assert out.weights.loc[d[10]].tolist() == [0.5, 0.0, -0.5]
    assert out.result.metrics.avg_turnover == pytest.approx(out.turnover.mean())


def test_borrow_charged_daily_on_shorts() -> None:
    panel, alpha = _hand_panel()
    panel = panel.select(["A", "B", "C"])
    cfg = BacktestConfig(
        start=date(2024, 1, 1), end=date(2024, 1, 19), rebalance="W", quantile=0.34,
        cost_bps=0.0, slippage_bps=0.0, borrow_bps_annual=252.0,
    )
    out = run_backtest(alpha.drop(columns="D"), panel, cfg, strategy="b")
    d = panel.dates
    assert out.costs[d[5]] == 0.0  # nothing held at the start of the trade day
    assert out.costs[d[7]] == pytest.approx(abs(out.weights.loc[d[6], "C"]) * 1e-4)


def test_universe_exit_and_nan_price() -> None:
    panel, alpha = _hand_panel(universe_drop_d=True)
    cfg = BacktestConfig(
        start=date(2024, 1, 1), end=date(2024, 1, 19), rebalance="W", quantile=0.25,
        cost_bps=0.0, slippage_bps=0.0, borrow_bps_annual=0.0,
    )
    out = run_backtest(alpha, panel, cfg, strategy="u")
    d = panel.dates
    assert out.weights.loc[d[5], "D"] > 0  # still held until the next rebalance
    assert out.weights.loc[d[9], "D"] > 0
    assert out.weights.loc[d[10], "D"] == 0.0  # force-exited
    px = panel.field("adj_close").copy()
    px.loc[d[10], "A"] = np.nan  # NaN price at the execution date -> zero weight
    p2 = PanelData(fields={"adj_close": px}, universe=panel.universe)
    out2 = run_backtest(alpha, p2, cfg, strategy="u")
    assert out2.weights.loc[d[10], "A"] == 0.0


def test_rebalance_dates() -> None:
    d = pd.bdate_range("2024-01-01", "2024-03-29")
    w = rebalance_dates(d, "W")
    assert all(x.dayofweek == 4 for x in w) and len(w) == 13
    m = rebalance_dates(d, "M")
    assert list(m) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29"),
                       pd.Timestamp("2024-03-29")]
    assert len(rebalance_dates(d, "D")) == len(d)


# ------------------------------------------------------------- construction
def test_construction_variants() -> None:
    a = pd.Series(np.arange(10.0), index=list("abcdefghij"))
    base = {"start": date(2020, 1, 1), "end": date(2021, 1, 1), "target_gross": 2.0}
    ls = construct_weights(a, BacktestConfig(**base, quantile=0.2))
    assert ls.abs().sum() == pytest.approx(2.0) and ls.sum() == pytest.approx(0.0)
    assert (ls > 0).sum() == 2 and ls["j"] > 0 and ls["a"] < 0
    lo = construct_weights(a, BacktestConfig(**base, quantile=0.2, long_only=True))
    assert lo.sum() == pytest.approx(2.0) and (lo >= 0).all()
    sw = construct_weights(a, BacktestConfig(**base, construction="signal_weighted"))
    assert sw.abs().sum() == pytest.approx(2.0) and sw.sum() == pytest.approx(0.0)
    swl = construct_weights(
        a, BacktestConfig(**base, construction="signal_weighted", long_only=True)
    )
    assert (swl >= 0).all() and swl.abs().sum() == pytest.approx(2.0)


def test_optimizer_requires_weight_fn_and_gets_clean_inputs(panel: PanelData) -> None:
    cfg = _cfg(panel, construction="optimizer", rebalance="M")
    alpha = _planted_alpha(panel)
    with pytest.raises(BacktestError):
        run_backtest(alpha, panel, cfg, strategy="o")
    calls: list[tuple[pd.Timestamp, int]] = []

    def fn(as_of: pd.Timestamp, a: pd.Series, prev: pd.Series, p: PanelData) -> pd.Series:
        assert a.notna().all()
        assert panel.universe.loc[as_of, a.index].all()
        assert p.dates.max() == as_of
        calls.append((as_of, len(prev)))
        return a / a.abs().sum()

    out = run_backtest(alpha, panel, cfg, strategy="o", weight_fn=fn)
    assert len(calls) > 10 and out.turnover.notna().all()


# ------------------------------------------------------------------- holdout
def test_holdout_lock(panel: PanelData) -> None:
    hs = panel.dates[400].date()
    alpha = _planted_alpha(panel)
    out = run_backtest(alpha, panel, _cfg(panel, holdout_start=hs), strategy="h")
    assert out.returns.index.max() < pd.Timestamp(hs)
    assert not out.result.used_holdout and out.result.notes
    cfg_ok = _cfg(panel, holdout_start=hs, allow_holdout=True)
    out2 = run_backtest(alpha, panel, cfg_ok, strategy="h")
    assert out2.result.used_holdout and out2.returns.index.max() > pd.Timestamp(hs)
    locked = _cfg(panel, start=panel.dates[450].date(), holdout_start=hs)
    with pytest.raises(HoldoutLockedError):
        run_backtest(alpha, panel, locked, strategy="h")


# --------------------------------------------------------------- cost funcs
def test_cost_functions() -> None:
    dw = np.array([0.1, -0.2, 0.0])
    assert trade_cost(dw, 5.0, 5.0) == pytest.approx(10e-4 * 0.3)
    assert one_way_turnover(dw) == pytest.approx(0.15)
    w = np.array([0.5, -0.3, -0.2])
    assert daily_borrow_cost(w, 252.0) == pytest.approx(0.5 * 1e-4)
    assert borrow_cost_rows(np.vstack([w, w]), 252.0) == pytest.approx([0.5e-4, 0.5e-4])
