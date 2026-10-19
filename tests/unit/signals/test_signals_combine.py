"""Signal construction: pipeline properties and strict absence of look-ahead."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aqp.core.errors import DataError
from aqp.core.panel import PanelData
from aqp.core.schemas import SignalSpec
from aqp.signals import build_signal, validate_signal
from aqp.testing.synthetic import SyntheticSpec, make_panel


@pytest.fixture(scope="module")
def panel() -> PanelData:
    return make_panel(SyntheticSpec(n_symbols=60, n_days=500))


@pytest.fixture(scope="module")
def factors(panel: PanelData) -> dict[str, pd.DataFrame]:
    return {
        "value": panel.field("book_to_market"),
        "rev": -panel.field("adj_close").pct_change(5),
        "noise": panel.field("noise_field"),
    }


def _spec(**kw: object) -> SignalSpec:
    base: dict[str, object] = {"name": "sig", "factors": ["value", "rev", "noise"]}
    base.update(kw)
    return SignalSpec(**base)  # type: ignore[arg-type]


def test_equal_weight_shape_and_standardisation(panel: PanelData, factors: dict) -> None:
    out = build_signal(_spec(), factors, panel)
    a = out.alpha
    row = a.iloc[300]
    assert row.notna().sum() == panel.universe.iloc[300].sum()
    assert row.mean() == pytest.approx(0.0, abs=1e-9) and row.std(ddof=0) == pytest.approx(1.0)
    assert a[~panel.universe].isna().all().all()  # nothing outside the universe
    assert np.allclose(out.weights.iloc[300], 1 / 3)


def test_sector_neutral(panel: PanelData, factors: dict) -> None:
    out = build_signal(_spec(neutralize=["sector"]), factors, panel)
    row = out.alpha.iloc[300].dropna()
    by_sector = row.groupby(panel.sector_of(row.index).to_numpy()).mean()
    assert by_sector.abs().max() < 1e-9


def test_beta_neutral(panel: PanelData, factors: dict) -> None:
    from aqp.core.stats import ewma_beta

    spec = _spec(factors=["value"], neutralize=["beta"])
    out = build_signal(spec, factors, panel)
    ret = panel.field("ret_1d")
    beta = ewma_beta(ret, ret.where(panel.universe).mean(axis=1))
    t = 400
    both = pd.concat([out.alpha.iloc[t], beta.iloc[t]], axis=1).dropna()
    assert abs(both.corr().iloc[0, 1]) < 1e-9
    # and the un-neutralised version is not orthogonal
    raw = build_signal(_spec(factors=["value"], neutralize=[]), factors, panel)
    both2 = pd.concat([raw.alpha.iloc[t], beta.iloc[t]], axis=1).dropna()
    assert abs(both2.corr().iloc[0, 1]) > 1e-3


def test_manual_weights_and_errors(panel: PanelData, factors: dict) -> None:
    spec = _spec(factors=["value", "rev"], weighting="manual",
                 manual_weights={"value": 3.0, "rev": 1.0})
    out = build_signal(spec, factors, panel)
    assert out.weights.iloc[100].tolist() == pytest.approx([0.75, 0.25])
    with pytest.raises(DataError):
        build_signal(_spec(factors=["value", "nope"]), factors, panel)


def test_smoothing_reduces_turnover(panel: PanelData, factors: dict) -> None:
    raw = build_signal(_spec(factors=["rev"]), factors, panel).alpha
    sm = build_signal(_spec(factors=["rev"], smoothing_halflife=5), factors, panel).alpha
    t_sm = validate_signal(sm, panel).implied_turnover
    assert t_sm < validate_signal(raw, panel).implied_turnover


@pytest.mark.parametrize("weighting", ["ic_weighted", "ridge"])
def test_data_driven_weights_find_signal(panel: PanelData, factors: dict, weighting: str) -> None:
    out = build_signal(_spec(weighting=weighting, ic_lookback_days=120), factors, panel)
    w = out.weights.iloc[250:]
    assert w["rev"].mean() > w["noise"].mean()
    assert out.alpha.iloc[:20].isna().all().all()  # warm-up -> no signal, no fallback
    if weighting == "ridge":  # monthly refit: weights constant within a month
        m = w.groupby(w.index.to_period("M")).nunique()
        assert (m.max(axis=1) <= 2).all()  # (first month of slice may straddle one refit)


@pytest.mark.parametrize("weighting", ["ic_weighted", "ridge"])
def test_no_lookahead_truncation_equivalence(panel: PanelData, factors: dict,
                                             weighting: str) -> None:
    spec = _spec(weighting=weighting, ic_lookback_days=120, neutralize=["sector", "beta"])
    full = build_signal(spec, factors, panel)
    for t in (260, 300, 399):
        part = build_signal(spec, factors, panel.slice(end=panel.dates[t]))
        np.testing.assert_allclose(part.alpha.iloc[t].to_numpy(), full.alpha.iloc[t].to_numpy(),
                                   equal_nan=True, atol=1e-12)
        np.testing.assert_allclose(part.weights.iloc[t].to_numpy(),
                                   full.weights.iloc[t].to_numpy(), atol=1e-12)


@pytest.mark.parametrize("weighting", ["ic_weighted", "ridge"])
def test_forbidden_window_ic_flip_changes_nothing(panel: PanelData, factors: dict,
                                                  weighting: str) -> None:
    """Invert the price path after t: IC in the forbidden window (s > t-h-1) flips sign,
    but alpha up to and including t must be bit-identical."""
    t = 330
    px = panel.field("adj_close")
    flipped = px.copy()
    flipped.iloc[t + 1 :] = (px.iloc[t].to_numpy() ** 2 / px.iloc[t + 1 :]).to_numpy()
    fields = {**panel.fields, "adj_close": flipped, "close": flipped}
    p2 = PanelData(fields=fields, universe=panel.universe, sectors=panel.sectors)
    # factors are price-independent here so only labels differ in the future
    f2 = {k: v for k, v in factors.items() if k != "rev"} | {"rev": factors["rev"]}
    spec = _spec(weighting=weighting, ic_lookback_days=120, neutralize=["sector"])
    a1 = build_signal(spec, factors, panel).alpha
    a2 = build_signal(spec, f2, p2).alpha
    np.testing.assert_allclose(a1.iloc[: t + 1].to_numpy(), a2.iloc[: t + 1].to_numpy(),
                               equal_nan=True, atol=1e-12)
    assert not np.allclose(a1.iloc[t + 40 :].to_numpy(), a2.iloc[t + 40 :].to_numpy(),
                           equal_nan=True)  # future weights do react to the future


def test_validate_signal_flags(panel: PanelData, factors: dict) -> None:
    good = build_signal(_spec(factors=["value", "rev"]), factors, panel).alpha
    d = validate_signal(good, panel)
    assert d.coverage > 0.95 and abs(d.mean_xs_std - 1.0) < 1e-6
    assert d.rank_autocorr_1 > d.rank_autocorr_5 and d.nan_fraction < 0.2
    assert "low_coverage" not in d.flags
    empty = validate_signal(good * np.nan, panel)
    assert empty.flags == ["empty_signal"] and not empty.ok
    sparse = good.where(np.random.default_rng(0).random(good.shape) < 0.3)
    assert "low_coverage" in validate_signal(sparse, panel).flags
    noisy = pd.DataFrame(np.random.default_rng(1).normal(size=good.shape), index=good.index,
                         columns=good.columns)
    assert "high_turnover" in validate_signal(noisy, panel).flags
