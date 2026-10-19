from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine

from aqp.core.db import make_engine
from aqp.core.errors import DataError
from aqp.core.panel import PanelData
from aqp.core.schemas import FactorSpec, FactorStatus
from aqp.factors import (
    EvalThresholds,
    FactorRegistry,
    RegistryError,
    all_library_factors,
    available_factors,
    evaluate_factor,
    max_corr,
)
from aqp.features import validate
from aqp.testing.synthetic import make_panel


@pytest.fixture(scope="module")
def panel() -> PanelData:
    return make_panel()


@pytest.fixture
def engine(tmp_path: Path) -> Engine:
    return make_engine(f"sqlite:///{(tmp_path / 'reg.db').as_posix()}")


# ------------------------------------------------------------------- library
def test_library_size_and_metadata() -> None:
    lib = all_library_factors()
    assert 10 <= len(lib) <= 14
    assert len({f.name for f in lib}) == len(lib)
    for f in lib:
        assert f.author == "library"
        assert f.description and f.rationale
        # every expression is valid given a panel with the derived PIT fundamentals
        fields = ["adj_close", "close", "volume", "high", "low", "book_to_market",
                  "shares_outstanding", "market_cap", "earnings_yield", "gross_profitability",
                  "roe", "asset_growth", "accruals"]
        validate(f.expression, [*fields, "ret_1d", "dollar_volume"])


def test_available_factors_skips_missing_fields(panel: PanelData) -> None:
    names = {f.name for f in available_factors(panel)}
    assert {"mom_12_1", "st_reversal_5d", "value_btm", "size", "low_vol_63"} <= names
    assert "gross_profitability" not in names  # no gross_profit field in the synthetic panel
    assert "accruals" not in names


def test_planted_factors_pass(panel: PanelData) -> None:
    lib = {f.name: f for f in all_library_factors()}
    for name in ("value_btm", "st_reversal_5d"):
        out = evaluate_factor(lib[name], panel)
        ev = out.evaluation
        assert ev.passed, ev.notes
        assert ev.ic_mean > 0 and ev.ic_tstat_nw >= 2.0
        assert ev.avg_coverage > 0.9
        assert len(ev.quantile_returns) == 5
        assert ev.quantile_returns[-1] > ev.quantile_returns[0]
        assert ev.long_short_sharpe > 0
        assert set(ev.ic_decay) == {1, 5, 10, 21}
        assert len(out.ic_series) == ev.n_dates
        assert list(out.quantile_returns.columns) == ["Q1", "Q2", "Q3", "Q4", "Q5"]


def test_noise_factor_fails(panel: PanelData) -> None:
    spec = FactorSpec(name="noise_rank", expression="rank(noise_field)")
    ev = evaluate_factor(spec, panel).evaluation
    assert not ev.passed
    assert ev.notes


def test_wrong_sign_fails_with_notes(panel: PanelData) -> None:
    spec = FactorSpec(name="anti_value", expression="-rank(book_to_market)")
    ev = evaluate_factor(spec, panel).evaluation
    assert not ev.passed
    assert any("IC" in n for n in ev.notes)


def test_thresholds_configurable(panel: PanelData) -> None:
    spec = FactorSpec(name="value_btm", expression="rank(book_to_market)")
    ev = evaluate_factor(spec, panel, thresholds=EvalThresholds(min_tstat=50.0)).evaluation
    assert not ev.passed
    ev2 = evaluate_factor(spec, panel, thresholds=EvalThresholds(min_coverage=1.01)).evaluation
    assert not ev2.passed and any("Coverage" in n for n in ev2.notes)


def test_warmup_dropped_and_window(panel: PanelData) -> None:
    spec = FactorSpec(name="mom", expression="rank(delay(pct_change(adj_close, 231), 21))")
    out = evaluate_factor(spec, panel, start="2020-01-01", end="2021-06-30")
    ev = out.evaluation
    assert ev.start.isoformat() >= "2020-01-01" and ev.end.isoformat() <= "2021-06-30"
    full = evaluate_factor(spec, panel).evaluation
    assert full.start == panel.dates[252].date()
    with pytest.raises(DataError):
        evaluate_factor(spec, panel, start="2030-01-01")


def test_universe_respected() -> None:
    p = make_panel()
    spec = FactorSpec(name="val_test", expression="rank(book_to_market)")
    ev = evaluate_factor(spec, p).evaluation
    # churned names reduce the average membership but coverage is measured within it
    assert ev.avg_coverage == pytest.approx(1.0)
    assert 0.0 <= ev.turnover <= 1.0


# ------------------------------------------------------------------ registry
def test_register_versioning_and_idempotency(engine: Engine) -> None:
    reg = FactorRegistry(engine)
    a = reg.register(FactorSpec(name="f1", expression="rank(close)"))
    assert a.version == 1 and a.status == FactorStatus.PROPOSED
    again = reg.register(FactorSpec(name="f1", expression="rank( close )"))
    assert again.version == 1
    b = reg.register(FactorSpec(name="f1", expression="rank(volume)"))
    assert b.version == 2
    assert reg.get("f1").version == 2
    assert reg.get("f1", 1).expression == "rank(close)"
    assert [f.name for f in reg.list()] == ["f1"]
    with pytest.raises(RegistryError):
        reg.get("nope")
    with pytest.raises(RegistryError):
        reg.get("f1", 9)


def test_status_transitions(engine: Engine) -> None:
    reg = FactorRegistry(engine)
    reg.register(FactorSpec(name="f1", expression="rank(close)"))
    with pytest.raises(RegistryError, match="Illegal"):
        reg.update_status("f1", FactorStatus.CANDIDATE)  # must be evaluated first
    reg.update_status("f1", FactorStatus.EVALUATED, "ran eval")
    reg.update_status("f1", FactorStatus.CANDIDATE)
    with pytest.raises(RegistryError, match="promote"):
        reg.update_status("f1", FactorStatus.PROMOTED)
    assert reg.get("f1").status == FactorStatus.CANDIDATE
    assert [f.name for f in reg.list(FactorStatus.CANDIDATE)] == ["f1"]
    assert reg.list(FactorStatus.PROPOSED) == []
    reg.update_status("f1", FactorStatus.RETIRED)
    with pytest.raises(RegistryError):
        reg.update_status("f1", FactorStatus.CANDIDATE)


def test_promote_requires_human(engine: Engine) -> None:
    reg = FactorRegistry(engine)
    reg.register(FactorSpec(name="f1", expression="rank(close)"))
    with pytest.raises(RegistryError):  # not a candidate yet
        reg.promote("f1", "human:alice")
    reg.update_status("f1", FactorStatus.EVALUATED)
    reg.update_status("f1", FactorStatus.CANDIDATE)
    for bad in ("agent:critic", "alice", "human:", ""):
        with pytest.raises(RegistryError, match="human"):
            reg.promote("f1", bad)
    assert reg.get("f1").status == FactorStatus.CANDIDATE
    assert reg.promote("f1", "human:alice").status == FactorStatus.PROMOTED
    assert reg.get("f1").status == FactorStatus.PROMOTED


def test_new_version_resets_to_proposed(engine: Engine) -> None:
    reg = FactorRegistry(engine)
    reg.register(FactorSpec(name="f1", expression="rank(close)"))
    reg.update_status("f1", FactorStatus.EVALUATED)
    v2 = reg.register(FactorSpec(name="f1", expression="rank(open)", status=FactorStatus.PROMOTED))
    assert v2.status == FactorStatus.PROPOSED and v2.version == 2


def test_evaluations_roundtrip(engine: Engine, panel: PanelData) -> None:
    reg = FactorRegistry(engine)
    spec = FactorSpec(name="value_btm", expression="rank(book_to_market)")
    reg.register(spec)
    assert reg.latest_evaluation("value_btm") is None
    ev = evaluate_factor(spec, panel).evaluation
    reg.add_evaluation(ev)
    got = reg.latest_evaluation("value_btm")
    assert got is not None and got.ic_mean == pytest.approx(ev.ic_mean)
    assert got.passed == ev.passed
    with pytest.raises(RegistryError):
        reg.add_evaluation(ev.model_copy(update={"factor_name": "ghost"}))


def test_correlation_to_existing(engine: Engine, panel: PanelData) -> None:
    reg = FactorRegistry(engine)
    for name, expr in (("value_btm", "rank(book_to_market)"),
                       ("noise", "rank(noise_field)"),
                       ("proposed_only", "rank(volume)")):
        reg.register(FactorSpec(name=name, expression=expr))
    for name in ("value_btm", "noise"):
        reg.update_status(name, FactorStatus.EVALUATED)
        reg.update_status(name, FactorStatus.CANDIDATE)
    probe = FactorSpec(name="probe", expression="zscore(book_to_market) * 2")
    corrs = reg.correlation_to_existing(probe, panel)
    assert set(corrs) == {"value_btm", "noise"}  # proposed factors are excluded
    assert corrs["value_btm"] == pytest.approx(1.0, abs=1e-9)
    assert abs(corrs["noise"]) < 0.1
    assert max_corr(corrs) == pytest.approx(1.0, abs=1e-9)
    assert reg.max_corr(probe, panel) == pytest.approx(1.0, abs=1e-9)
    assert max_corr({}) is None
    only_prom = reg.correlation_to_existing(probe, panel, statuses=(FactorStatus.PROMOTED,))
    assert only_prom == {}
