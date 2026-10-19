from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aqp.core.panel import PanelData
from aqp.risk import estimate_risk_model
from aqp.testing.synthetic import SyntheticSpec, make_panel


@pytest.fixture(scope="module")
def panel() -> PanelData:
    return make_panel(SyntheticSpec(n_symbols=40, n_days=420, churn=False))


def test_cov_psd_symmetric(panel: PanelData) -> None:
    snap = estimate_risk_model(panel, panel.dates[-1])
    sigma = snap.cov()
    assert np.allclose(sigma, sigma.T)
    assert np.linalg.eigvalsh(sigma.to_numpy()).min() > -1e-10
    assert list(sigma.index) == snap.symbols
    assert (snap.specific_var > 0).all()
    assert snap.betas.mean() == pytest.approx(1.0, abs=0.05)  # EW market beta averages to 1


def test_no_lookahead(panel: PanelData) -> None:
    as_of = panel.dates[300]
    base = estimate_risk_model(panel, as_of)
    fields = {k: v.copy() for k, v in panel.fields.items()}
    for v in fields.values():
        v.iloc[301:] = v.iloc[301:] * 3.7 + 1.0  # corrupt the future
    mod = PanelData(fields=fields, universe=panel.universe, sectors=panel.sectors)
    other = estimate_risk_model(mod, as_of)
    pd.testing.assert_frame_equal(base.B, other.B)
    pd.testing.assert_frame_equal(base.F, other.F)
    pd.testing.assert_series_equal(base.specific_var, other.specific_var)


def test_predicted_vol_close_to_realised(panel: PanelData) -> None:
    as_of = panel.dates[300]
    snap = estimate_risk_model(panel, as_of)
    w = pd.Series(1.0 / len(snap.symbols), index=snap.symbols)
    rets = panel.field("ret_1d")[snap.symbols].iloc[301:420]
    realised = float((rets @ w).std() * np.sqrt(252))
    assert 0.6 < snap.portfolio_vol(w) / realised < 1.6
    # a market-neutral book has lower factor (market) exposure than a long book
    ls = pd.Series(np.where(np.arange(len(w)) % 2 == 0, 0.02, -0.02), index=w.index)
    assert abs(snap.factor_exposures(ls)["MKT"]) < abs(snap.factor_exposures(w)["MKT"])


def test_decomposition_adds_up(panel: PanelData) -> None:
    snap = estimate_risk_model(panel, panel.dates[-1])
    w = pd.Series(np.linspace(-0.02, 0.02, len(snap.symbols)), index=snap.symbols)
    dec = snap.risk_decomposition(w)
    dense = float(w.to_numpy() @ snap.cov().to_numpy() @ w.to_numpy())
    assert dec.total_var == pytest.approx(dense, rel=1e-9)
    assert dec.by_factor.sum() == pytest.approx(dec.factor_var)
    assert 0.0 <= dec.factor_share <= 1.0


def test_short_history_symbols_excluded() -> None:
    p = make_panel(SyntheticSpec(n_symbols=30, n_days=300, churn=False))
    fields = {k: v.copy() for k, v in p.fields.items()}
    fields["adj_close"].iloc[:250, 0] = np.nan  # S000 has only ~50 observations
    q = PanelData(fields=fields, universe=p.universe, sectors=p.sectors)
    snap = estimate_risk_model(q, q.dates[-1])
    assert "S000" not in snap.symbols
    assert len(snap.symbols) == 29
