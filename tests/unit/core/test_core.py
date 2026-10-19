from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aqp.core.errors import DataError
from aqp.core.panel import PanelData
from aqp.core.schemas import (
    DecisionKind,
    DecisionRequest,
    FactorSpec,
    SignalSpec,
)
from aqp.core.stats import cs_zscore, newey_west_tstat, rank_ic
from aqp.testing.synthetic import make_panel


@pytest.fixture(scope="module")
def panel() -> PanelData:
    return make_panel()


def test_panel_alignment_and_slicing(panel: PanelData) -> None:
    sub = panel.slice("2020-01-01", "2020-06-30")
    assert sub.dates.min() >= pd.Timestamp("2020-01-01")
    assert sub.field("ret_1d").shape == sub.field("adj_close").shape
    with pytest.raises(DataError):
        PanelData(fields={"adj_close": panel.field("adj_close")},
                  universe=panel.universe.iloc[:-1])


def test_forward_returns_never_use_same_day(panel: PanelData) -> None:
    fr = panel.forward_returns(1)
    px = panel.field("adj_close")
    t = 10
    expected = px.iloc[t + 2] / px.iloc[t + 1] - 1
    np.testing.assert_allclose(fr.iloc[t].to_numpy(), expected.to_numpy())


def test_planted_alpha_is_detectable(panel: PanelData) -> None:
    fr = panel.forward_returns(1)
    ic_value = rank_ic(panel.field("book_to_market"), fr)
    ic_noise = rank_ic(panel.field("noise_field"), fr)
    assert newey_west_tstat(ic_value) > 2.0
    assert abs(newey_west_tstat(ic_noise)) < 2.5


def test_zscore_rows() -> None:
    df = pd.DataFrame([[1.0, 2.0, 3.0], [2.0, 2.0, np.nan]])
    z = cs_zscore(df)
    assert z.iloc[0].mean() == pytest.approx(0.0)
    assert z.iloc[1].isna().all()  # zero std -> NaN, not inf


def test_contracts_validate() -> None:
    f = FactorSpec(name="mom_12_1", expression="  rank( ts_sum(ret_1d, 231) )  ")
    assert f.expression == "rank( ts_sum(ret_1d, 231) )"
    with pytest.raises(ValueError):
        FactorSpec(name="Bad Name", expression="x")
    with pytest.raises(ValueError):
        SignalSpec(name="s", factors=["a", "b"], weighting="manual", manual_weights={"a": 1.0})
    with pytest.raises(ValueError):
        DecisionRequest(decision_type="x", kind=DecisionKind.CHOICE, question="?", options=["a"])
    kw = {"decision_type": "x", "kind": DecisionKind.PREDICATE, "question": "q",
          "context": {"a": 1}}
    r1 = DecisionRequest(**kw)
    r2 = DecisionRequest(**kw)
    assert r1.inputs_hash == r2.inputs_hash and r1.id != r2.id
