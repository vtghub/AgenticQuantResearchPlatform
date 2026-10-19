from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aqp.core.errors import DSLError, LookAheadError
from aqp.core.panel import PanelData
from aqp.features import describe_operators, evaluate, explain, parse, to_string, validate
from aqp.features.dsl.operators import get_registry
from aqp.testing.synthetic import SyntheticSpec, make_panel


@pytest.fixture(scope="module")
def panel() -> PanelData:
    return make_panel(SyntheticSpec(n_symbols=30, n_days=320))


VALID = [
    "rank(adj_close)",
    "-rank(pct_change(adj_close, 5))",
    "zscore(ts_mean(ret_1d, 20)) + demean(book_to_market)",
    "winsorize(zscore(volume), 2.5)",
    "winsorize(volume)",
    "sector_neutral(rank(volume))",
    "scale(ret_1d)",
    "sign(delta(adj_close, 3)) * abs(ret_1d)",
    "log(volume) / signed_sqrt(volume)",
    "clip(ret_1d, -0.05, 0.05)",
    "max(ret_1d, 0) - min(ret_1d, 0)",
    "ts_std(ret_1d, 10) + ts_min(close, 5) - ts_max(close, 5) + ts_sum(ret_1d, 3)",
    "ts_rank(close, 15) * ts_zscore(close, 15)",
    "ts_corr(ret_1d, volume, 20) + ts_cov(ret_1d, volume, 20)",
    "ewm_mean(ret_1d, 10) + ts_skew(ret_1d, 30) + decay_linear(ret_1d, 8)",
    "delay(close, 2) / close",
    "rank(market_cap)",
    "(1 + 2) * rank(volume)",
]


@pytest.mark.parametrize("expr", VALID)
def test_valid_expressions_evaluate(expr: str, panel: PanelData) -> None:
    out = evaluate(expr, panel)
    assert out.shape == panel.field("adj_close").shape
    assert not np.isinf(out.to_numpy()).any()
    # masked to the universe
    assert out.where(~panel.universe).isna().all().all()
    assert out.notna().to_numpy().any()


def test_inf_becomes_nan(panel: PanelData) -> None:
    out = evaluate("volume / (volume - volume)", panel)
    assert out.isna().all().all()


def test_rank_is_cross_sectional_on_universe(panel: PanelData) -> None:
    r = evaluate("rank(volume)", panel)
    t = panel.dates[200]
    n = int(panel.universe.loc[t].sum())
    assert r.loc[t].max() == pytest.approx(1.0)
    assert r.loc[t].notna().sum() == n


def test_market_cap_alias(panel: PanelData) -> None:
    out = evaluate("market_cap", panel)
    expect = panel.masked(panel.field("close") * panel.field("shares_outstanding"))
    pd.testing.assert_frame_equal(out, expect)
    info = validate("market_cap", panel.available_fields)
    assert info.fields == ("market_cap",)


def test_ts_ops_match_pandas(panel: PanelData) -> None:
    out = evaluate("ts_mean(close, 10)", panel)
    expect = panel.masked(panel.field("close").rolling(10).mean())
    pd.testing.assert_frame_equal(out, expect)
    d = evaluate("delay(close, 3)", panel)
    pd.testing.assert_frame_equal(d, panel.masked(panel.field("close").shift(3)))


def test_ts_rank_and_decay_linear_values() -> None:
    idx = pd.bdate_range("2020-01-01", periods=5)
    px = pd.DataFrame({"A": [1.0, 3.0, 2.0, 5.0, 4.0]}, index=idx)
    uni = px.notna()
    p = PanelData(fields={"adj_close": px}, universe=uni)
    tr = evaluate("ts_rank(adj_close, 3)", p)["A"].to_numpy()
    np.testing.assert_allclose(tr[2:], [2 / 3, 1.0, 2 / 3])
    dl = evaluate("decay_linear(adj_close, 2)", p)["A"].to_numpy()
    np.testing.assert_allclose(
        dl[1:], [(1 * 1 + 2 * 3) / 3, (3 + 2 * 2) / 3, (2 + 2 * 5) / 3, (5 + 2 * 4) / 3]
    )


def test_scale_sum_abs_is_one(panel: PanelData) -> None:
    s = evaluate("scale(ret_1d)", panel).dropna(how="all")
    np.testing.assert_allclose(s.abs().sum(axis=1).to_numpy(), 1.0)


BAD = [
    ("close.mean()", "attribute"),
    ("__import__('os').system('x')", "attribute"),
    ("lambda: 1", "lambda"),
    ("close[0]", "subscript"),
    ("'abc'", "string"),
    ("rank(close) if True else 1", "conditional"),
    ("import os", "Syntax error"),
    ("rank(close) > 1", "comparison"),
    ("[1, 2]", "list"),
    ("rank(close) ** 2", "not allowed"),
    ("not_a_field + 1", "Unknown field"),
    ("foo(close)", "Unknown operator"),
    ("rank", "operator, not a field"),
    ("rank()", "takes 1"),
    ("rank(close, close)", "takes 1"),
    ("ts_mean(close)", "takes 2"),
    ("ts_mean(close, volume)", "integer literal"),
    ("ts_mean(close, 2.5)", "integer literal"),
    ("ts_mean(close, 0)", "out of range"),
    ("ts_mean(close, 757)", "out of range"),
    ("delay(close, -1)", "look-ahead"),
    ("winsorize(close, volume)", "numeric literal"),
    ("winsorize(close, z=2)", "keyword"),
    ("True", "numeric literals"),
    ("", "empty"),
    ("rank(close) +", "Syntax error"),
]


@pytest.mark.parametrize(("expr", "needle"), BAD)
def test_rejected_inputs(expr: str, needle: str, panel: PanelData) -> None:
    with pytest.raises(DSLError) as ei:
        evaluate(expr, panel)
    assert needle.lower() in str(ei.value).lower()


def test_negative_lag_is_lookahead_error() -> None:
    with pytest.raises(LookAheadError):
        parse("delay(close, -5)")


def test_messages_list_valid_options(panel: PanelData) -> None:
    with pytest.raises(DSLError) as e1:
        validate("nope", panel.available_fields)
    assert "book_to_market" in str(e1.value)
    with pytest.raises(DSLError) as e2:
        parse("foo(close)")
    assert "ts_mean" in str(e2.value) and "rank" in str(e2.value)


def test_depth_and_node_limits() -> None:
    deep = "close"
    for _ in range(13):
        deep = f"abs({deep})"
    with pytest.raises(DSLError, match="deeply"):
        parse(deep)
    ok = "close"
    for _ in range(10):
        ok = f"abs({ok})"
    assert validate(ok, ["close"]).depth == 11
    wide = " + ".join(["close"] * 31)  # 31 leaves + 30 ops = 61 nodes
    with pytest.raises(DSLError):
        parse(wide)
    with pytest.raises(DSLError):
        parse("(" * 500 + "close" + ")" * 500)
    with pytest.raises(DSLError, match="too long"):
        parse("close + " * 400 + "close")


def test_node_limit_message() -> None:
    wide = "abs(" + ", ".join(["1"] * 3) + ")"  # arity error, not node error
    with pytest.raises(DSLError):
        parse(wide)
    many = "+".join(["max(close, volume)"] * 15)  # 15*3 + 14 = 59 nodes but depth 15
    with pytest.raises(DSLError):
        parse(many)


def test_explain_and_lookback() -> None:
    expr = "rank(delay(pct_change(adj_close, 231), 21))"
    info = validate(expr, ["adj_close"])
    assert info.max_lookback == 252
    assert info.fields == ("adj_close",)
    assert set(info.ops) == {"rank", "delay", "pct_change"}
    text = explain(expr)
    assert "252" in text and "pct_change" in text
    assert validate("ts_mean(ts_std(ret_1d, 20), 10)", ["adj_close", "ret_1d"]).max_lookback == 29
    assert validate("rank(close)", ["close"]).max_lookback == 0


def test_canonical_roundtrip() -> None:
    node = parse("-rank( delay(close,  3) ) + 2*volume")
    again = parse(to_string(node))
    assert again == node


def test_describe_operators_covers_registry() -> None:
    text = describe_operators()
    for name, op in get_registry().items():
        assert op.signature in text, name
    assert len(get_registry()) >= 28
