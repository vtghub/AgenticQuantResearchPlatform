from __future__ import annotations

import pandas as pd
import pytest

from aqp.core.config import Settings
from aqp.core.errors import ConfigError
from aqp.core.schemas import RiskLimits, Severity
from aqp.risk import check_portfolio, estimate_risk_model, load_limits
from aqp.testing.synthetic import SyntheticSpec, make_panel


def test_load_limits_merges_strategy() -> None:
    d = load_limits()
    assert d.max_gross == 2.0 and not d.long_only
    lo = load_limits("long_only_demo")
    assert lo.long_only and lo.max_gross == 1.0 and lo.max_position == d.max_position
    assert load_limits("does_not_exist") == d


def test_load_limits_invalid(tmp_path) -> None:
    (tmp_path / "limits.yaml").write_text("default:\n  max_gross: -1\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_limits(settings=Settings(config_dir=tmp_path))
    (tmp_path / "limits.yaml").write_text(
        "default:\n  target_ann_vol: 0.5\n  max_ann_vol: 0.1\n", encoding="utf-8"
    )
    with pytest.raises(ConfigError):
        load_limits(settings=Settings(config_dir=tmp_path))


@pytest.fixture(scope="module")
def setup():
    p = make_panel(SyntheticSpec(n_symbols=24, n_days=300, churn=False))
    return estimate_risk_model(p, p.dates[-1]), p.sectors


LIM = RiskLimits(max_gross=1.0, max_net_abs=0.05, max_position=0.1, max_sector_net_abs=0.1,
                 max_beta_abs=0.2, max_turnover=0.5, target_ann_vol=0.05, max_ann_vol=0.10,
                 max_adv_participation=0.05, min_price=5.0, max_names=10, long_only=False)


def _good(risk) -> pd.Series:
    w = pd.Series(0.0, index=risk.symbols)
    w.iloc[0], w.iloc[1] = 0.01, -0.01
    return w


def _limits_hit(res) -> set[str]:
    return {b.limit for b in res.breaches}


def test_clean_portfolio_passes(setup) -> None:
    risk, sec = setup
    res = check_portfolio(_good(risk), LIM, risk=risk, sectors=sec)
    assert res.passed and not res.breaches
    assert res.gross == pytest.approx(0.02) and res.net == pytest.approx(0.0)
    assert res.ex_ante_vol is not None and res.beta is not None


def test_each_breach_detected(setup) -> None:
    risk, sec = setup
    syms = risk.symbols
    kw = {"risk": risk, "sectors": sec}

    w = pd.Series(0.09, index=syms)  # gross 2.16 & net & sector & beta & vol & names
    hit = _limits_hit(check_portfolio(w, LIM, **kw))
    assert {"max_gross", "max_net_abs", "max_sector_net_abs", "max_names", "max_beta_abs",
            "max_ann_vol"} <= hit

    w = _good(risk)
    w.iloc[0] = 0.2
    assert "max_position" in _limits_hit(check_portfolio(w, LIM, **kw))

    w = _good(risk)
    assert "long_only" in _limits_hit(
        check_portfolio(w, LIM.model_copy(update={"long_only": True}), **kw)
    )

    prev = _good(risk) * -1
    res = check_portfolio(_good(risk), LIM.model_copy(update={"max_turnover": 0.01}),
                          prev_weights=prev, **kw)
    assert "max_turnover" in _limits_hit(res)

    adv = pd.Series(1e6, index=syms)
    res = check_portfolio(_good(risk), LIM, adv_dollar=adv, nav=1e8, **kw)  # trade 1e6 vs cap 5e4
    assert "max_adv_participation" in _limits_hit(res)
    ok = check_portfolio(_good(risk), LIM, adv_dollar=adv * 1000, nav=1e8, **kw)
    assert "max_adv_participation" not in _limits_hit(ok)

    px = pd.Series(50.0, index=syms)
    px.iloc[0] = 3.0
    assert "min_price" in _limits_hit(check_portfolio(_good(risk), LIM, prices=px, **kw))


def test_vol_warn_vs_hard(setup) -> None:
    risk, sec = setup
    w = pd.Series(0.0, index=risk.symbols)
    w.iloc[:12] = 0.08
    w.iloc[12:] = -0.08  # market-neutral-ish, sizeable
    for _scale in (1.0,):
        vol = risk.portfolio_vol(w)
        lim = LIM.model_copy(update={"max_gross": 5.0, "max_position": 0.5, "max_names": 99,
                                     "max_sector_net_abs": 5.0, "max_net_abs": 5.0,
                                     "max_beta_abs": 5.0, "target_ann_vol": vol * 0.9,
                                     "max_ann_vol": vol * 1.5})
        res = check_portfolio(w, lim, risk=risk, sectors=sec)
        assert res.passed
        assert [b.severity for b in res.breaches] == [Severity.WARN]
        lim2 = lim.model_copy(update={"max_ann_vol": vol * 0.95})
        assert not check_portfolio(w, lim2, risk=risk, sectors=sec).passed
