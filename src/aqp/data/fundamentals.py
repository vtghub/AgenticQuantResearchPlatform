"""Point-in-time alignment of SEC fundamentals onto a trading-date panel.

Rule: a value filed on date D becomes visible on the first business day
*strictly after* D (filings can land after the close, so same-day use would be
look-ahead), then is forward-filled until a newer filing supersedes it. It is
never visible earlier.

Simplifications (documented, deliberate):
* Flow items (net_income, gross_profit, ...) use annual (FY / 10-K) values only,
  so they update once a year and can be up to ~15 months stale (no TTM build).
* Balance-sheet / instant items (assets, equity, shares, ...) use the latest
  filing of any 10-K/10-Q.
* Out-of-order filings (e.g. a 10-K/A for an older period) never overwrite a
  value for a *later* period (period_end is forced non-decreasing in filed order).
* Business days ignore exchange holidays; a value may therefore appear on a
  holiday-adjacent weekday only if that date is a panel date (we reindex to the
  panel's own dates, which is conservative: visibility is never earlier).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

from aqp.core.errors import DataError
from aqp.core.interfaces import FUNDAMENTAL_COLUMNS

FLOW = ("net_income", "revenue", "gross_profit", "operating_income", "cfo")
INSTANT = ("total_assets", "total_liabilities", "equity", "cash", "shares_outstanding")


def _visible_events(sub: pd.DataFrame) -> pd.DataFrame:
    """Rows for one (symbol, concept) -> events [eff, value, period_end] with monotone period."""
    sub = sub.sort_values(["filed", "period_end"])
    keep = sub["period_end"] >= sub["period_end"].cummax()
    sub = sub[keep].copy()
    sub["eff"] = sub["filed"] + BDay(1)
    return sub.drop_duplicates("eff", keep="last")[["eff", "value", "period_end"]]


def _to_wide(
    rows: pd.DataFrame, dates: pd.DatetimeIndex, symbols: list[str], value_col: str = "value"
) -> pd.DataFrame:
    """Events (symbol, eff, value) -> forward-filled wide frame on ``dates``."""
    if rows.empty:
        return pd.DataFrame(np.nan, index=dates, columns=symbols)
    piv = rows.pivot_table(index="eff", columns="symbol", values=value_col, aggfunc="last")
    idx = piv.index.union(dates)
    wide = piv.reindex(idx).ffill().reindex(dates)
    return wide.reindex(columns=symbols).astype(float)


def _concept_wide(
    fund: pd.DataFrame, concept: str, dates: pd.DatetimeIndex, symbols: list[str], annual: bool
) -> pd.DataFrame:
    sub = fund[fund["concept"] == concept]
    if annual:
        sub = sub[sub["fiscal_period"] == "FY"]
    parts = []
    for sym, g in sub.groupby("symbol"):
        ev = _visible_events(g)
        ev["symbol"] = sym
        parts.append(ev)
    rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return _to_wide(rows, dates, symbols)


def _asset_growth(
    fund: pd.DataFrame, dates: pd.DatetimeIndex, symbols: list[str]
) -> pd.DataFrame:
    sub = fund[(fund["concept"] == "total_assets") & (fund["fiscal_period"] == "FY")]
    parts = []
    for sym, g in sub.groupby("symbol"):
        # latest filing per fiscal year end, then yoy growth, visible at that filing's date
        last = g.sort_values("filed").drop_duplicates("period_end", keep="last")
        last = last.sort_values("period_end")
        last = last.assign(growth=last["value"].pct_change())
        last = last.dropna(subset=["growth"])
        if last.empty:
            continue
        ev = last.sort_values(["filed", "period_end"])
        ev = ev[ev["period_end"] >= ev["period_end"].cummax()]
        ev = ev.assign(eff=ev["filed"] + BDay(1), symbol=sym)
        parts.append(ev.drop_duplicates("eff", keep="last")[["eff", "symbol", "growth"]])
    rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return _to_wide(rows, dates, symbols, value_col="growth")


def _safe_div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return (a / b.where(b != 0)).replace([np.inf, -np.inf], np.nan)


def align_fundamentals_pit(
    fund_long: pd.DataFrame,
    prices_panel_dates: pd.DatetimeIndex,
    symbols: list[str] | pd.Index,
    close: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Return derived wide fields (dates x symbols), all strictly PIT.

    Fields: market_cap, book_to_market, earnings_yield, gross_profitability, roe,
    asset_growth, accruals, shares_outstanding.
    """
    dates = pd.DatetimeIndex(prices_panel_dates)
    syms = [str(s) for s in symbols]
    if not dates.is_monotonic_increasing:
        raise DataError("panel dates must be sorted")
    fund = fund_long
    if fund.empty:
        fund = pd.DataFrame(columns=FUNDAMENTAL_COLUMNS)
    fund = fund.assign(
        period_end=pd.to_datetime(fund["period_end"]),
        filed=pd.to_datetime(fund["filed"]),
        value=fund["value"].astype(float),
    )
    px = close.reindex(index=dates, columns=syms)

    w = {c: _concept_wide(fund, c, dates, syms, annual=True) for c in FLOW}
    w.update({c: _concept_wide(fund, c, dates, syms, annual=False) for c in INSTANT})

    shares = w["shares_outstanding"]
    mcap = px * shares
    return {
        "market_cap": mcap,
        "shares_outstanding": shares,
        "book_to_market": _safe_div(w["equity"], mcap),
        "earnings_yield": _safe_div(w["net_income"], mcap),
        "gross_profitability": _safe_div(w["gross_profit"], w["total_assets"]),
        "roe": _safe_div(w["net_income"], w["equity"]),
        "asset_growth": _asset_growth(fund, dates, syms),
        "accruals": _safe_div(w["net_income"] - w["cfo"], w["total_assets"]),
    }
