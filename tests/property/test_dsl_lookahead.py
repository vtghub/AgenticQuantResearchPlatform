"""No look-ahead: evaluating on panel.slice(end=T) equals the full panel for rows <= T."""

from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from aqp.core.errors import DSLError
from aqp.features import evaluate, validate
from aqp.testing.synthetic import SyntheticSpec, make_panel

PANEL = make_panel(SyntheticSpec(n_symbols=20, n_days=200, seed=3))
FIELDS = ["adj_close", "volume", "ret_1d", "book_to_market", "noise_field", "market_cap"]

windows = st.integers(min_value=1, max_value=40)
fields = st.sampled_from(FIELDS)
CS1 = ["rank", "zscore", "demean", "sector_neutral", "scale", "sign", "abs", "signed_sqrt", "log"]
TS1 = ["ts_mean", "ts_std", "ts_sum", "ts_min", "ts_max", "ts_rank", "ts_zscore", "delay",
       "delta", "pct_change", "ewm_mean", "decay_linear"]


def exprs(depth: int) -> st.SearchStrategy[str]:
    if depth == 0:
        return fields
    sub = exprs(depth - 1)
    return st.one_of(
        sub,
        st.tuples(st.sampled_from(CS1), sub).map(lambda t: f"{t[0]}({t[1]})"),
        st.tuples(st.sampled_from(TS1), sub, windows).map(lambda t: f"{t[0]}({t[1]}, {t[2]})"),
        st.tuples(st.sampled_from(["ts_corr", "ts_cov"]), sub, sub, st.integers(3, 40)).map(
            lambda t: f"{t[0]}({t[1]}, {t[2]}, {t[3]})"
        ),
        st.tuples(sub, st.sampled_from(["+", "-", "*", "/"]), sub).map(
            lambda t: f"({t[0]} {t[1]} {t[2]})"
        ),
        st.tuples(st.sampled_from(["max", "min"]), sub, sub).map(
            lambda t: f"{t[0]}({t[1]}, {t[2]})"
        ),
        sub.map(lambda e: f"winsorize({e}, 2)"),
        sub.map(lambda e: f"clip({e}, -1, 1)"),
        sub.map(lambda e: f"(-{e})"),
    )


@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
@given(expr=exprs(3), cut=st.integers(min_value=30, max_value=190))
def test_slice_equals_full_up_to_t(expr: str, cut: int) -> None:
    try:
        validate(expr, PANEL.available_fields)
    except DSLError:
        assume(False)  # generator may exceed depth/node limits
    t = PANEL.dates[cut]
    full = evaluate(expr, PANEL).loc[:t]
    part = evaluate(expr, PANEL.slice(end=t))
    pd.testing.assert_frame_equal(full, part, check_exact=False, rtol=1e-9, atol=1e-12)
    assert np.array_equal(full.isna().to_numpy(), part.isna().to_numpy())
