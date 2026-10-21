"""The dashboard's read-only query layer."""

from __future__ import annotations

import pandas as pd
import pytest
from sqlalchemy import text

from aqp.core.config import Settings
from aqp.core.db import make_engine
from aqp.ui import queries as q


def test_overview_reflects_the_demo_run(demo_settings: Settings) -> None:
    e = q.readonly_engine(demo_settings)
    o = q.overview(e, demo_settings)
    assert o["active_strategies"] == 1 and o["n_factors"] > 0 and o["n_trials"] > 0
    assert o["equity"] == 100_000.0 and o["last_research"] is not None


def test_factors_have_latest_evaluation(demo_settings: Settings) -> None:
    f = q.factors(q.readonly_engine(demo_settings))
    assert {"st_reversal_5d", "value_btm"} <= set(f["name"])
    row = f[f["name"] == "st_reversal_5d"].iloc[0]
    assert row["status"] == "candidate" and row["t_stat"] > 2
    assert f["name"].is_unique  # latest version per factor only
    hist = q.factor_history(q.readonly_engine(demo_settings), "st_reversal_5d")
    assert len(hist) >= 1 and "t_stat" in hist


def test_trials_and_backtests(demo_settings: Settings) -> None:
    e = q.readonly_engine(demo_settings)
    t = q.trials(e)
    assert set(t["kind"]) == {"screen", "backtest"}
    b = q.backtests(e)
    assert len(b) >= 1 and b["sharpe"].notna().all() and b["n_trials"].iloc[0] >= 1
    d = q.backtest_detail(e, b["run_id"].iloc[0])
    assert d["metrics"]["sharpe"] == pytest.approx(b["sharpe"].iloc[0])


def test_strategies_batches_orders_fills(demo_settings: Settings) -> None:
    e = q.readonly_engine(demo_settings)
    s = q.strategies(e)
    assert s.loc[0, "status"] == "active" and s.loc[0, "approved_by"] == "human:demo"
    b = q.batches(e)
    assert b.loc[0, "status"] == "completed" and b.loc[0, "orders"] > 0
    assert b.loc[0, "gross_notional"] > 0 and "human:demo" in b.loc[0, "approved_by"]
    d = q.batch_detail(e, b.loc[0, "batch_id"])
    orders = q.batch_orders(d)
    assert len(orders) == b.loc[0, "orders"] and (orders["status"] == "filled").all()
    f = q.fills(e)
    assert len(f) == len(orders) and {"buy", "sell"} <= set(f["side"])


def test_agents_and_decisions(demo_settings: Settings) -> None:
    e = q.readonly_engine(demo_settings)
    runs = q.agent_runs(e)
    assert not runs.empty and {"agent", "status", "seconds"} <= set(runs.columns)
    dec = q.decisions(e)
    assert "backtest.overfit_risk" in set(dec["decision_type"])


def test_account_history_and_empty_positions(demo_settings: Settings) -> None:
    e = q.readonly_engine(demo_settings)
    h = q.account_history(e)
    assert len(h) == 1 and h["equity"].iloc[0] == 100_000.0
    assert q.positions(e, demo_settings).empty  # in-memory demo broker has no paper tables


def test_report_loading_and_cycle_table(demo_settings: Settings) -> None:
    reports = q.load_reports(demo_settings, "research")
    assert len(reports) == 1 and reports[0]["_when"].year == 2026
    cyc = q.research_cycles(reports)
    assert cyc.loc[0, "strategy_saved"] and cyc.loc[0, "n_trials"] >= 1
    fac = q.report_factors(reports[0])
    assert {"name", "status", "t_stat", "why"} <= set(fac.columns)


def test_dashboard_engine_cannot_write(demo_settings: Settings) -> None:
    e = q.readonly_engine(demo_settings)
    with pytest.raises(Exception, match="readonly"), e.begin() as c:
        c.execute(text("CREATE TABLE should_not_exist (x INTEGER)"))


def test_fresh_install_gives_empty_frames_not_errors(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path / "d",
                        db_url=f"sqlite:///{(tmp_path / 'fresh.sqlite').as_posix()}")
    make_engine(settings.db_url).dispose()
    (tmp_path / "fresh.sqlite").touch()
    e = q.readonly_engine(settings)
    for fn in (q.factors, q.trials, q.backtests, q.strategies, q.batches, q.fills,
               q.account_history, q.agent_runs, q.decisions, q.ingest_history):
        assert isinstance(fn(e), pd.DataFrame) and fn(e).empty
    assert q.positions(e, settings).empty and q.load_reports(settings) == []
    o = q.overview(e, settings)
    assert o["equity"] is None and o["n_factors"] == 0
    assert q.price_coverage(settings) == {}
