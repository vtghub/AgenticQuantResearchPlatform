"""Classic published factors, expressed in the safe DSL.

Sign convention: higher value => higher expected return, so "bad" characteristics
(size, asset growth, accruals, volatility, ...) carry a leading minus.
Fundamental factors use the point-in-time *derived* fields produced by
``aqp.data.fundamentals.align_fundamentals_pit`` (``book_to_market``,
``earnings_yield``, ``gross_profitability``, ``roe``, ``asset_growth``,
``accruals``, ``market_cap``), so ratios are computed once, consistently.
"""

from __future__ import annotations

from aqp.core.errors import DSLError
from aqp.core.panel import PanelData
from aqp.core.schemas import FactorFamily, FactorSpec
from aqp.features.dsl import validate


def _f(name: str, expr: str, family: FactorFamily, desc: str, why: str) -> FactorSpec:
    return FactorSpec(name=name, expression=expr, family=family, description=desc,
                      rationale=why, author="library")


_LIBRARY: tuple[FactorSpec, ...] = (
    _f("mom_12_1", "rank(delay(pct_change(adj_close, 231), 21))", FactorFamily.MOMENTUM,
       "12-month return skipping the most recent month.",
       "Slow information diffusion and investor under-reaction (Jegadeesh-Titman); "
       "skipping the last month avoids short-term reversal."),
    _f("st_reversal_5d", "-rank(pct_change(adj_close, 5))", FactorFamily.REVERSAL,
       "Negative of the trailing 5-day return.",
       "Liquidity provision: recent losers bounce as price pressure from "
       "liquidity demand dissipates."),
    _f("value_btm", "rank(book_to_market)", FactorFamily.VALUE,
       "Book-to-market ratio.",
       "Cheap stocks earn a risk premium or are mispriced relative to fundamentals."),
    _f("earnings_yield", "rank(earnings_yield)", FactorFamily.VALUE,
       "Net income over market capitalisation.",
       "Earnings-based valuation; high yield signals cheap earnings power."),
    _f("gross_profitability", "rank(gross_profitability)", FactorFamily.QUALITY,
       "Gross profit over total assets (Novy-Marx).",
       "Productive firms are under-priced relative to their cash-generating ability."),
    _f("roe_quality", "rank(roe)", FactorFamily.QUALITY,
       "Return on equity.",
       "Profitable firms with high returns on capital tend to keep outperforming."),
    _f("low_vol_63", "-rank(ts_std(ret_1d, 63))", FactorFamily.LOW_VOL,
       "Negative 63-day realised volatility.",
       "Leverage constraints and lottery preferences make low-risk stocks "
       "under-priced (low-volatility anomaly)."),
    _f("size", "-rank(log(market_cap))", FactorFamily.SIZE,
       "Negative log market capitalisation (small minus big).",
       "Small caps earn a premium for illiquidity and limited analyst coverage."),
    _f("amihud_illiquidity", "rank(ts_mean(abs(ret_1d) / dollar_volume, 21))",
       FactorFamily.LIQUIDITY,
       "Amihud illiquidity: mean |return| per dollar traded over 21 days.",
       "Investors demand compensation for holding hard-to-trade securities."),
    _f("asset_growth", "-rank(asset_growth)", FactorFamily.GROWTH,
       "Negative one-year growth in total assets.",
       "Aggressive balance-sheet expansion is followed by low returns "
       "(empire building, over-investment)."),
    _f("accruals", "-rank(accruals)", FactorFamily.QUALITY,
       "Negative scaled accruals (net income minus operating cash flow).",
       "High accruals indicate lower earnings quality that investors over-value (Sloan)."),
    _f("max_effect", "-rank(ts_max(ret_1d, 21))", FactorFamily.OTHER,
       "Negative maximum daily return over 21 days.",
       "Investors overpay for lottery-like payoffs (Bali-Cakici-Whitelaw MAX effect)."),
)


def all_library_factors() -> list[FactorSpec]:
    return [f.model_copy() for f in _LIBRARY]


def available_factors(panel: PanelData) -> list[FactorSpec]:
    """Library factors whose fields exist on ``panel``."""
    out = []
    for spec in _LIBRARY:
        try:
            validate(spec.expression, panel.available_fields)
        except DSLError:
            continue  # a required field is missing from this panel
        out.append(spec.model_copy())
    return out
