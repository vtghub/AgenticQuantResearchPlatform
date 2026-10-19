"""Offline tests for aqp.data (HTTP mocked with respx, yfinance monkeypatched)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
import respx
from sqlalchemy import create_engine

from aqp.core.errors import DataSourceError
from aqp.core.interfaces import FUNDAMENTAL_COLUMNS, PRICE_COLUMNS
from aqp.data import (
    Catalog,
    EdgarFundamentalsSource,
    FredMacroSource,
    IngestService,
    ParquetStore,
    SP500UniverseSource,
    YFinancePriceSource,
    align_fundamentals_pit,
    jump_candidates,
    run_price_checks,
)
from aqp.data.sources import edgar as edgar_mod
from aqp.data.sources import fred as fred_mod
from aqp.data.sources import yfinance_source as yf_mod


def make_prices(symbols: list[str], n: int = 40, start: str = "2024-01-02") -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.bdate_range(start, periods=n)
    rows = []
    for s in symbols:
        px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        for i, d in enumerate(dates):
            rows.append(
                (d, s, px[i], px[i] * 1.01, px[i] * 0.99, px[i], px[i], 1e6 * (1 + rng.random()))
            )
    return pd.DataFrame(rows, columns=PRICE_COLUMNS)


# ------------------------------------------------------------------ store
def test_store_roundtrip_and_dedupe(tmp_path: Path) -> None:
    store = ParquetStore(str(tmp_path / "s"))
    df = make_prices(["AAA", "BBB"], n=10, start="2023-12-20")  # spans two years
    store.write_prices(df)
    store.write_prices(df)  # idempotent
    changed = df.copy()
    changed.loc[(changed.symbol == "AAA") & (changed.date == changed.date.iloc[0]), "close"] = 7.0
    store.write_prices(changed)
    out = store.read_prices()
    assert len(out) == len(df)
    assert out.loc[(out.symbol == "AAA") & (out.date == df.date.iloc[0]), "close"].iloc[0] == 7.0
    assert (tmp_path / "s" / "prices" / "year=2023").exists()
    assert (tmp_path / "s" / "prices" / "year=2024").exists()
    sub = store.read_prices(["BBB"], date(2024, 1, 1), date(2024, 1, 3))
    assert set(sub.symbol) == {"BBB"} and sub.date.max() <= pd.Timestamp("2024-01-03")
    assert list(sub.columns) == PRICE_COLUMNS
    assert not any(p.name.startswith("part.parquet.tmp") for p in tmp_path.rglob("*"))


def test_store_other_datasets(tmp_path: Path) -> None:
    store = ParquetStore(str(tmp_path))
    macro = pd.DataFrame({"VIXCLS": [1.0, 2.0], "DGS10": [3.0, np.nan]},
                         index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    store.write_macro(macro)
    got = store.read_macro(start=date(2024, 1, 3))
    assert got.index.tolist() == [pd.Timestamp("2024-01-03")] and got["VIXCLS"].iloc[0] == 2.0
    store.write_sectors(pd.Series({"A": "Tech", "B": "Energy"}))
    assert store.read_sectors()["B"] == "Energy"
    mem = pd.DataFrame({"date": pd.to_datetime(["2024-01-02"] * 2), "symbol": ["A", "B"]})
    store.write_membership(mem)
    assert len(store.read_membership(symbols=["A"])) == 1


# ---------------------------------------------------------------- quality
def test_quality_catches_planted_errors() -> None:
    df = make_prices(["AAA", "BBB", "CCC"], n=60)
    d = df.date.unique()
    # non-positive
    df.loc[(df.symbol == "AAA") & (df.date == d[3]), "low"] = -1.0
    # high < low
    m = (df.symbol == "BBB") & (df.date == d[5])
    df.loc[m, ["high", "low"]] = df.loc[m, ["low", "high"]].to_numpy()
    # extreme jump (adj_close) in CCC with reversal next day
    m = (df.symbol == "CCC") & (df.date == d[20])
    df.loc[m, "adj_close"] = df.loc[m, "adj_close"] * 1.6
    # stale in AAA
    df.loc[(df.symbol == "AAA") & df.date.isin(d[30:37]), "close"] = 50.0
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)  # duplicate
    rep = run_price_checks(df)
    checks = {i.check for i in rep.issues}
    assert {"duplicate_rows", "non_positive_price", "high_lt_low", "extreme_jump",
            "stale_price"} <= checks
    assert not rep.passed
    assert run_price_checks(make_prices(["X"])).passed

    cands = jump_candidates(df)
    assert any(c["symbol"] == "CCC" and c["ret"] > 0.5 for c in cands)
    import json

    json.dumps(cands)  # JSON-serialisable


# -------------------------------------------------------------------- PIT
def test_pit_alignment_filed_day_not_visible() -> None:
    dates = pd.bdate_range("2024-01-02", "2024-06-28")
    close = pd.DataFrame(10.0, index=dates, columns=["AAA"])
    filed = pd.Timestamp("2024-02-15")  # Thursday
    rows = [
        ("AAA", "equity", "2023-12-31", filed, 1000.0, "10-K", "FY"),
        ("AAA", "shares_outstanding", "2023-12-31", filed, 100.0, "10-K", "FY"),
        ("AAA", "net_income", "2023-12-31", filed, 50.0, "10-K", "FY"),
    ]
    fund = pd.DataFrame(rows, columns=FUNDAMENTAL_COLUMNS)
    out = align_fundamentals_pit(fund, dates, ["AAA"], close)
    mc = out["market_cap"]["AAA"]
    assert np.isnan(mc.loc[:filed]).all()  # not visible on filing day or before
    assert mc.loc["2024-02-16"] == 1000.0  # visible next business day
    assert out["book_to_market"]["AAA"].loc["2024-06-28"] == 1.0
    assert out["earnings_yield"]["AAA"].loc["2024-03-01"] == 0.05


def test_pit_friday_filing_visible_monday_and_restatement_order() -> None:
    dates = pd.bdate_range("2024-01-02", "2024-12-31")
    close = pd.DataFrame(10.0, index=dates, columns=["AAA"])
    rows = [
        ("AAA", "shares_outstanding", "2023-12-31", "2024-03-01", 100.0, "10-K", "FY"),  # Friday
        ("AAA", "shares_outstanding", "2024-03-31", "2024-05-10", 120.0, "10-Q", "Q1"),
        # late amendment for an older period must not overwrite the newer value
        ("AAA", "shares_outstanding", "2023-12-31", "2024-06-03", 999.0, "10-K/A", "FY"),
    ]
    fund = pd.DataFrame(rows, columns=FUNDAMENTAL_COLUMNS)
    sh = align_fundamentals_pit(fund, dates, ["AAA"], close)["shares_outstanding"]["AAA"]
    assert np.isnan(sh.loc["2024-03-01"])
    assert sh.loc["2024-03-04"] == 100.0
    assert sh.loc["2024-05-10"] == 100.0 and sh.loc["2024-05-13"] == 120.0
    assert sh.loc["2024-12-31"] == 120.0


def test_asset_growth_and_accruals() -> None:
    dates = pd.bdate_range("2022-01-03", "2024-12-31")
    close = pd.DataFrame(10.0, index=dates, columns=["AAA"])
    rows = [
        ("AAA", "total_assets", "2022-12-31", "2023-02-10", 100.0, "10-K", "FY"),
        ("AAA", "total_assets", "2023-12-31", "2024-02-09", 120.0, "10-K", "FY"),
        ("AAA", "net_income", "2023-12-31", "2024-02-09", 20.0, "10-K", "FY"),
        ("AAA", "cfo", "2023-12-31", "2024-02-09", 12.0, "10-K", "FY"),
    ]
    out = align_fundamentals_pit(pd.DataFrame(rows, columns=FUNDAMENTAL_COLUMNS), dates,
                                 ["AAA"], close)
    assert out["asset_growth"]["AAA"].loc["2024-12-31"] == pytest.approx(0.2)
    assert np.isnan(out["asset_growth"]["AAA"].loc["2024-02-09"])
    assert out["accruals"]["AAA"].loc["2024-12-31"] == pytest.approx(8.0 / 120.0)


# ------------------------------------------------------------------ sp500
SP_HTML = """
<html><body>
<table id="constituents"><thead><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th></tr>
</thead><tbody>
<tr><td>AAA</td><td>Alpha</td><td>Technology</td></tr>
<tr><td>BBB</td><td>Beta</td><td>Energy</td></tr>
<tr><td>NEW</td><td>Newco</td><td>Health Care</td></tr>
</tbody></table>
<table id="changes"><thead>
<tr><th rowspan="2">Effective Date</th><th colspan="2">Added</th><th colspan="2">Removed</th>
<th rowspan="2">Reason</th></tr>
<tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr></thead><tbody>
<tr><td>March 15, 2024</td><td>NEW</td><td>Newco</td><td>OLD</td><td>Oldco</td><td>x</td></tr>
</tbody></table>
</body></html>
"""


def test_sp500_reconstruction() -> None:
    src = SP500UniverseSource(html=SP_HTML)
    m = src.membership(date(2024, 3, 11), date(2024, 3, 19))
    by_day = m.groupby("date")["symbol"].apply(set)
    assert by_day[pd.Timestamp("2024-03-14")] == {"AAA", "BBB", "OLD"}
    assert by_day[pd.Timestamp("2024-03-15")] == {"AAA", "BBB", "NEW"}
    assert src.sectors()["NEW"] == "Health Care"


# ------------------------------------------------------------------ edgar
def _fact(
    end: str, val: float, filed: str, fp: str, form: str, start: str | None
) -> dict[str, Any]:
    d: dict[str, Any] = {"end": end, "val": val, "filed": filed, "fp": fp, "form": form,
                         "fy": 2023, "accn": "x"}
    if start:
        d["start"] = start
    return d


FACTS = {
    "cik": 1,
    "facts": {
        "us-gaap": {
            "Assets": {"units": {"USD": [_fact("2023-12-31", 500.0, "2024-02-20", "FY", "10-K",
                                               None)]}},
            "NetIncomeLoss": {"units": {"USD": [
                _fact("2023-12-31", 40.0, "2024-02-20", "FY", "10-K", "2023-01-01"),
                _fact("2023-09-30", 30.0, "2023-11-01", "Q3", "10-Q", "2023-01-01"),  # YTD
                _fact("2023-09-30", 11.0, "2023-11-01", "Q3", "10-Q", "2023-07-01"),
            ]}},
            "SalesRevenueNet": {"units": {"USD": [
                _fact("2023-12-31", 200.0, "2024-02-20", "FY", "10-K", "2023-01-01")]}},
        },
        "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
            _fact("2024-02-10", 77.0, "2024-02-20", "FY", "10-K", None)]}}},
    },
}


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(edgar_mod.time, "sleep", lambda _s: None)


@respx.mock
def test_edgar_parsing_and_cache(tmp_path: Path) -> None:
    respx.get(edgar_mod.TICKERS_URL).mock(return_value=httpx.Response(
        200, json={"0": {"cik_str": 1, "ticker": "AAA", "title": "Alpha"}}))
    route = respx.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000000001.json").mock(
        return_value=httpx.Response(200, json=FACTS))
    src = EdgarFundamentalsSource(cache_dir=tmp_path / "c", user_agent="test ua@example.com")
    df = src.fetch_fundamentals(["AAA", "ZZZ"])
    assert list(df.columns) == FUNDAMENTAL_COLUMNS
    got = {(r.concept, r.fiscal_period): r.value for r in df.itertuples()}
    assert got[("total_assets", "FY")] == 500.0
    assert got[("net_income", "FY")] == 40.0
    assert got[("net_income", "Q3")] == 11.0  # YTD row dropped
    assert got[("revenue", "FY")] == 200.0
    assert got[("shares_outstanding", "FY")] == 77.0
    assert set(df.filed) == {pd.Timestamp("2023-11-01"), pd.Timestamp("2024-02-20")}
    assert route.calls.last.request.headers["user-agent"] == "test ua@example.com"
    src.fetch_fundamentals(["AAA"])
    assert route.call_count == 1  # served from cache


@respx.mock
def test_edgar_http_error(tmp_path: Path) -> None:
    respx.get(edgar_mod.TICKERS_URL).mock(return_value=httpx.Response(500))
    src = EdgarFundamentalsSource(cache_dir=tmp_path)
    with pytest.raises(DataSourceError):
        src.fetch_fundamentals(["AAA"])


# ------------------------------------------------------------------- fred
@respx.mock
def test_fred_csv_parse_and_lag() -> None:
    csv = "observation_date,VIXCLS\n2024-01-04,13.0\n2024-01-05,.\n2024-01-08,14.5\n"
    respx.get(fred_mod.CSV_URL, params={"id": "VIXCLS"}).mock(
        return_value=httpx.Response(200, text=csv))
    out = FredMacroSource().fetch_series(["VIXCLS"], date(2024, 1, 1), date(2024, 1, 31))
    assert out["VIXCLS"].to_dict() == {pd.Timestamp("2024-01-05"): 13.0,
                                       pd.Timestamp("2024-01-09"): 14.5}


# --------------------------------------------------------------- yfinance
def test_yfinance_source(monkeypatch: pytest.MonkeyPatch) -> None:
    idx = pd.DatetimeIndex(pd.bdate_range("2024-01-02", periods=3), name="Date")
    cols = pd.MultiIndex.from_product(
        [["BRK-B", "AAPL"], ["Open", "High", "Low", "Close", "Adj Close", "Volume"]])
    raw = pd.DataFrame(10.0, index=idx, columns=cols)
    raw.loc[idx[2], ("AAPL", "Close")] = np.nan
    raw.loc[idx[2], [("AAPL", c) for c in ["Open", "High", "Low", "Adj Close", "Volume"]]] = np.nan
    calls: list[list[str]] = []

    def fake_download(tickers: list[str], **kw: Any) -> pd.DataFrame:
        calls.append(tickers)
        assert kw["auto_adjust"] is False and kw["group_by"] == "ticker"
        return raw

    monkeypatch.setattr(yf_mod.yf, "download", fake_download)
    out = YFinancePriceSource().fetch_prices(["BRK.B", "AAPL"], date(2024, 1, 2), date(2024, 1, 4))
    assert calls[0] == ["BRK-B", "AAPL"]
    assert list(out.columns) == PRICE_COLUMNS
    assert set(out.symbol) == {"BRK.B", "AAPL"}
    assert len(out) == 5  # all-NaN row dropped
    assert out.date.dt.tz is None

    monkeypatch.setattr(yf_mod.yf, "download", lambda *a, **k: pd.DataFrame())
    with pytest.raises(DataSourceError):
        YFinancePriceSource().fetch_prices(["ZZZ"], date(2024, 1, 2), date(2024, 1, 4))


# ------------------------------------------------------------ end-to-end
class FakePrices:
    name = "fake_px"

    def __init__(self) -> None:
        self.df = make_prices(["AAA", "BBB", "OLD"], n=60)

    def fetch_prices(self, symbols: Any, start: date, end: date) -> pd.DataFrame:
        d = self.df
        return d[d.symbol.isin(list(symbols))].reset_index(drop=True)


class FakeFund:
    name = "fake_f"

    def fetch_fundamentals(self, symbols: Any) -> pd.DataFrame:
        rows = []
        for s in symbols:
            rows += [
                (s, "equity", "2023-12-31", "2024-01-15", 500.0, "10-K", "FY"),
                (s, "shares_outstanding", "2023-12-31", "2024-01-15", 50.0, "10-K", "FY"),
            ]
        df = pd.DataFrame(rows, columns=FUNDAMENTAL_COLUMNS)
        df["period_end"] = pd.to_datetime(df["period_end"])
        df["filed"] = pd.to_datetime(df["filed"])
        return df


class FakeMacro:
    name = "fake_m"

    def fetch_series(self, series_ids: Any, start: date, end: date) -> pd.DataFrame:
        idx = pd.bdate_range(start, end)
        return pd.DataFrame({s: np.arange(len(idx), dtype=float) for s in series_ids}, index=idx)


def test_ingest_and_load_panel_end_to_end(tmp_path: Path) -> None:
    uni = SP500UniverseSource(html=SP_HTML)
    cat = Catalog(create_engine(f"sqlite:///{(tmp_path / 'cat.sqlite').as_posix()}"))
    svc = IngestService(ParquetStore(str(tmp_path / "store")), FakePrices(), FakeFund(),
                        FakeMacro(), uni, cat)
    start, end = date(2024, 1, 2), date(2024, 3, 22)
    # NEW has no prices (like a delisted name) -> panel simply lacks it
    report = svc.ingest_prices(start, end, ["AAA", "BBB", "OLD"])
    assert report.passed
    svc.ingest_universe(start, end)
    assert svc.ingest_fundamentals(["AAA", "BBB", "OLD"]) == 6
    assert svc.ingest_macro(start, end, ["VIXCLS"]) > 0
    assert cat.latest("prices", "2024") is not None

    panel = svc.load_panel(start, end)
    assert list(panel.symbols) == ["AAA", "BBB", "OLD"]
    assert panel.sectors["AAA"] == "Technology"
    # OLD is a member until 2024-03-14 and not afterwards
    assert panel.universe.loc["2024-03-14", "OLD"]
    assert not panel.universe.loc["2024-03-15", "OLD"]
    assert panel.universe.loc["2024-01-02", "AAA"]
    # fundamentals PIT: filed 2024-01-15 -> visible 2024-01-16
    mc = panel.field("market_cap")["AAA"]
    assert np.isnan(mc.loc["2024-01-15"]) and mc.loc["2024-01-16"] > 0
    assert panel.has("book_to_market")
    assert not svc.load_macro(start, end).empty


@pytest.mark.network
def test_fred_live_smoke() -> None:
    out = FredMacroSource().fetch_series(["DGS10"], date(2024, 1, 1), date(2024, 2, 1))
    assert not out.empty
