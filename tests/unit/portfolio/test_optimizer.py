from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aqp.core.errors import OptimizationError
from aqp.core.schemas import OptimizerConfig, RiskLimits
from aqp.portfolio import optimize
from aqp.risk import check_portfolio, estimate_risk_model
from aqp.testing.synthetic import SyntheticSpec, make_panel

NAV = 1e8


@pytest.fixture(scope="module")
def env():
    p = make_panel(SyntheticSpec(n_symbols=40, n_days=320, churn=False))
    risk = estimate_risk_model(p, p.dates[-1])
    rng = np.random.default_rng(0)
    alpha = pd.Series(rng.normal(size=len(risk.symbols)), index=risk.symbols)
    adv = p.field("dollar_volume").tail(20).mean()
    px = p.field("close").iloc[-1]
    return risk, alpha, p.sectors, adv, px


LIM = RiskLimits(max_gross=1.5, max_net_abs=0.05, max_position=0.06, max_sector_net_abs=0.05,
                 max_beta_abs=0.05, max_turnover=0.8, target_ann_vol=0.08, max_ann_vol=0.12,
                 max_adv_participation=0.05, min_price=5.0, max_names=100)
CFG = OptimizerConfig(vol_target=False)


def _kw(env):
    risk, alpha, sec, adv, px = env
    return {"sectors": sec, "adv_dollar": adv, "nav": NAV, "prices": px}, risk, alpha


def _check(env, w, lim, prev=None):
    risk, _, sec, adv, px = env
    return check_portfolio(w, lim, risk=risk, sectors=sec, prev_weights=prev, adv_dollar=adv,
                           nav=NAV, prices=px)


def test_long_short_satisfies_all_limits(env) -> None:
    kw, risk, alpha = _kw(env)
    res = optimize(alpha, risk, LIM, CFG, **kw)
    assert res.status.startswith("optimal") and not res.relaxed
    chk = _check(env, res.weights, LIM)
    assert chk.passed, chk.breaches
    assert res.weights.abs().sum() > 0.5  # actually invests
    assert res.expected_alpha > 0
    assert res.ex_ante_vol == pytest.approx(risk.portfolio_vol(res.weights))
    # tiny weights are cleaned
    nz = res.weights[res.weights != 0]
    assert (nz.abs() >= 1e-5).all()


def test_long_only(env) -> None:
    kw, risk, alpha = _kw(env)
    lim = LIM.model_copy(update={"long_only": True, "max_gross": 1.0, "max_net_abs": 1.0,
                                 "max_sector_net_abs": 0.5, "max_beta_abs": 1.5,
                                 "max_position": 0.08})
    res = optimize(alpha, risk, lim, CFG, **kw)
    assert (res.weights >= 0).all()
    assert _check(env, res.weights, lim).passed
    assert res.weights.sum() > 0.01


def test_monotone_in_alpha(env) -> None:
    kw, risk, alpha = _kw(env)
    base = optimize(alpha, risk, LIM, CFG, **kw).weights
    top = alpha.idxmax()
    boosted = alpha.copy()
    boosted[top] += 1.5
    w2 = optimize(boosted, risk, LIM, CFG, **kw).weights
    assert w2[top] >= base[top] - 1e-6
    corr = np.corrcoef(alpha, base.reindex(alpha.index))[0, 1]
    assert corr > 0.3


def test_turnover_respected(env) -> None:
    kw, risk, alpha = _kw(env)
    prev = optimize(alpha, risk, LIM, CFG, **kw).weights
    new_alpha = -alpha  # flip: would like to fully reverse
    lim = LIM.model_copy(update={"max_turnover": 0.3})
    res = optimize(new_alpha, risk, lim, CFG, prev_weights=prev, **kw)
    assert not res.relaxed
    assert (res.weights - prev.reindex(res.weights.index).fillna(0)).abs().sum() <= 0.3 + 1e-6
    assert _check(env, res.weights, lim, prev).passed


def test_turnover_relaxation_recorded(env) -> None:
    kw, risk, alpha = _kw(env)
    prev = pd.Series(0.0, index=risk.symbols)
    prev.iloc[0] = 0.5  # stale position far above max_position, can't be fixed in 0.01 turnover
    lim = LIM.model_copy(update={"max_turnover": 0.01})
    kw["adv_dollar"] = kw["adv_dollar"] * 1e3
    res = optimize(alpha, risk, lim, CFG, prev_weights=prev, **kw)
    assert res.relaxed == ["max_turnover"]
    assert res.weights.abs().max() <= lim.max_position + 1e-6


def test_min_price_exclusion(env) -> None:
    kw, risk, alpha = _kw(env)
    px = kw["prices"].copy()
    cheap = alpha.nlargest(3).index
    px[cheap] = 2.0
    kw["prices"] = px
    res = optimize(alpha, risk, LIM, CFG, **kw)
    assert (res.weights[cheap] == 0).all()
    kw["prices"] = None  # without the price filter they would be held
    assert (optimize(alpha, risk, LIM, CFG, **kw).weights[cheap] != 0).any()


def test_missing_from_risk_model_zero_weight(env) -> None:
    kw, risk, alpha = _kw(env)
    a = pd.concat([alpha, pd.Series({"ZZZ": 5.0})])
    prev = pd.Series({"YYY": 0.01})
    res = optimize(a, risk, LIM, CFG, prev_weights=prev, **kw)
    assert res.weights["ZZZ"] == 0 and res.weights["YYY"] == 0


def test_infeasible_raises(env) -> None:
    kw, risk, alpha = _kw(env)
    # ADV so small nothing can trade, while stale book violates position cap -> infeasible
    prev = pd.Series(0.0, index=risk.symbols)
    prev.iloc[0] = 0.5
    kw["adv_dollar"] = kw["adv_dollar"] * 1e-9
    with pytest.raises(OptimizationError):
        optimize(alpha, risk, LIM, CFG, prev_weights=prev, **kw)


def test_vol_target_honoured(env) -> None:
    kw, risk, alpha = _kw(env)
    cfg = OptimizerConfig(vol_target=True, risk_aversion=1.0, alpha_scale=0.1)
    lim = LIM.model_copy(update={"max_gross": 3.0, "max_position": 0.1, "max_beta_abs": 0.2,
                                 "max_sector_net_abs": 0.2, "max_net_abs": 0.2,
                                 "target_ann_vol": 0.03, "max_ann_vol": 0.20})
    off = optimize(alpha, risk, lim, cfg.model_copy(update={"vol_target": False}), **kw)
    on = optimize(alpha, risk, lim, cfg, **kw)
    assert off.ex_ante_vol > 0.03  # scaling down is exercised
    assert on.ex_ante_vol == pytest.approx(0.03, rel=0.02)
    assert _check(env, on.weights, lim).passed
    # scaling up never exceeds hard limits / max vol
    cfg2 = OptimizerConfig(vol_target=True, risk_aversion=1000.0)
    up = optimize(alpha, risk, lim, cfg2, **kw)
    assert up.ex_ante_vol <= lim.max_ann_vol + 1e-6
    assert _check(env, up.weights, lim).passed


def test_max_names_cap(env) -> None:
    kw, risk, alpha = _kw(env)
    lim = LIM.model_copy(update={"max_names": 12, "max_position": 0.12})
    res = optimize(alpha, risk, lim, CFG, **kw)
    assert (res.weights.abs() > 1e-6).sum() <= 12
    assert _check(env, res.weights, lim).passed


def test_risk_aversion_multiplier_reduces_risk(env) -> None:
    kw, risk, alpha = _kw(env)
    lim = LIM.model_copy(update={"max_ann_vol": 0.5, "max_gross": 6.0, "max_position": 0.5,
                                 "max_sector_net_abs": 5.0, "max_net_abs": 5.0,
                                 "max_beta_abs": 5.0})
    lo = optimize(alpha, risk, lim, CFG, risk_aversion_multiplier=0.5, **kw)
    hi = optimize(alpha, risk, lim, CFG, risk_aversion_multiplier=2.0, **kw)
    assert hi.ex_ante_vol < lo.ex_ante_vol
