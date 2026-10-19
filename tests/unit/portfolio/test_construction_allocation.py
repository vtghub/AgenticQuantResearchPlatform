from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aqp.core.schemas import OptimizerConfig, RiskLimits, TargetPortfolio
from aqp.portfolio import allocate, build_target_portfolio, optimizer_weight_fn
from aqp.portfolio.construction import bucket_multiplier
from aqp.testing.synthetic import SyntheticSpec, make_panel

LIM = RiskLimits(max_gross=1.5, max_net_abs=0.05, max_position=0.06, max_sector_net_abs=0.05,
                 max_beta_abs=0.05, max_turnover=0.8, target_ann_vol=0.08, max_ann_vol=0.12,
                 max_adv_participation=0.05, min_price=5.0, max_names=100)


@pytest.fixture(scope="module")
def panel():
    return make_panel(SyntheticSpec(n_symbols=40, n_days=320, churn=False))


def _alpha(panel) -> pd.Series:
    rng = np.random.default_rng(1)
    return pd.Series(rng.normal(size=panel.symbols.size), index=panel.symbols)


def test_bucket_mapping() -> None:
    assert bucket_multiplier("low") == 0.5
    assert bucket_multiplier("medium") == 1.0
    assert bucket_multiplier("high") == 2.0
    assert bucket_multiplier(None) == 1.0
    with pytest.raises(ValueError):
        bucket_multiplier("extreme")


def test_build_target_portfolio(panel) -> None:
    as_of = panel.dates[-1]
    tp = build_target_portfolio("demo", _alpha(panel), panel, as_of, 1e8, limits=LIM,
                                opt_config=OptimizerConfig(vol_target=False),
                                risk_aversion_bucket="medium")
    assert isinstance(tp, TargetPortfolio)
    assert tp.strategy == "demo" and tp.as_of == as_of.date() and tp.nav == 1e8
    assert tp.risk_check.passed, tp.risk_check.breaches
    assert tp.weights and all(v != 0 for v in tp.weights.values())
    assert tp.gross == pytest.approx(tp.risk_check.gross)
    assert tp.risk_aversion_bucket == "medium" and tp.solver_status == "optimal"
    assert tp.ex_ante_vol == pytest.approx(tp.risk_check.ex_ante_vol)
    with pytest.raises(ValueError):
        build_target_portfolio("demo", _alpha(panel), panel, as_of, 1e8, limits=LIM,
                               risk_aversion_bucket="yolo")


def test_bucket_scales_risk(panel) -> None:
    as_of = panel.dates[-1]
    lim = LIM.model_copy(update={"max_ann_vol": 0.5, "max_gross": 6.0, "max_position": 0.5,
                                 "max_sector_net_abs": 5.0, "max_net_abs": 5.0,
                                 "max_beta_abs": 5.0})
    cfg = OptimizerConfig(vol_target=False)
    lo = build_target_portfolio("d", _alpha(panel), panel, as_of, 1e8, limits=lim, opt_config=cfg,
                                risk_aversion_bucket="low")
    hi = build_target_portfolio("d", _alpha(panel), panel, as_of, 1e8, limits=lim, opt_config=cfg,
                                risk_aversion_bucket="high")
    assert hi.ex_ante_vol < lo.ex_ante_vol


def test_weight_fn_short_loop(panel) -> None:
    fn = optimizer_weight_fn(LIM, OptimizerConfig(vol_target=False), nav=1e8)
    prev = pd.Series(dtype=float)
    alpha = _alpha(panel)
    for d in panel.dates[[260, 261, 290, 319]]:
        sub = panel.slice(end=d)
        w = fn(d, alpha, prev, sub)
        assert isinstance(w, pd.Series) and w.abs().sum() > 0
        assert w.abs().sum() <= LIM.max_gross + 1e-6
        prev = w
    # warm-up: not enough history -> holds previous (empty) book rather than crashing
    early = fn(panel.dates[50], alpha, pd.Series(dtype=float), panel.slice(end=panel.dates[50]))
    assert early.empty


def test_allocation_methods() -> None:
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": rng.normal(0, 0.01, 300), "b": rng.normal(0, 0.02, 300),
                       "c": rng.normal(0, 0.04, 300)})
    for m in ("equal", "inverse_vol", "risk_parity"):
        w = allocate(df, m)
        assert sum(w.values()) == pytest.approx(1.0)
        assert all(v > 0 for v in w.values())
    eq = allocate(df, "equal")
    assert eq["a"] == pytest.approx(1 / 3)
    iv = allocate(df, "inverse_vol")
    assert iv["a"] > iv["b"] > iv["c"]
    rp = allocate(df, "risk_parity")
    assert rp["a"] > rp["b"] > rp["c"]
    # ERC: risk contributions equal
    x = np.array([rp[c] for c in df.columns])
    cov = df.cov().to_numpy()
    rc = x * (cov @ x)
    assert rc.std() / rc.mean() < 0.05


def test_allocation_caps() -> None:
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"a": rng.normal(0, 0.005, 300), "b": rng.normal(0, 0.02, 300),
                       "c": rng.normal(0, 0.03, 300)})
    for m in ("equal", "inverse_vol", "risk_parity"):
        w = allocate(df, m, caps={"a": 0.4})
        assert sum(w.values()) == pytest.approx(1.0)
        assert w["a"] <= 0.4 + 1e-9
    with pytest.raises(ValueError):
        allocate(df, "equal", caps={"a": 0.2, "b": 0.2, "c": 0.2})
    with pytest.raises(ValueError):
        allocate(df, "nope")  # type: ignore[arg-type]
    assert allocate(df[["a"]]) == {"a": 1.0}
