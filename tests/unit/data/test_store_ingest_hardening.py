"""Remote-store (simulated bucket), incremental ingest and quality-gate tests."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.fs as pafs
import pytest
from sqlalchemy import create_engine
from test_data_package import FakeFund, FakeMacro, make_prices

from aqp.data import Catalog, IngestService, ParquetStore, quality_gate
from aqp.data import ingest as ingest_mod
from aqp.data import store as store_mod
from aqp.data.sources.sp500 import SP500UniverseSource


def _bucket_store(tmp_path: Path) -> ParquetStore:
    (tmp_path / "bucket").mkdir()
    sub = pafs.SubTreeFileSystem(str(tmp_path / "bucket"), pafs.LocalFileSystem())
    return ParquetStore("aqp/store", filesystem=sub)


# ------------------------------------------------------------- remote store
def test_store_on_simulated_bucket(tmp_path: Path) -> None:
    store = _bucket_store(tmp_path)
    df = make_prices(["AAA", "BBB"], n=10, start="2023-12-20")
    store.write_prices(df)
    store.write_prices(df)
    out = store.read_prices()
    assert len(out) == len(df)
    sub = store.read_prices(["BBB"], date(2024, 1, 1), date(2024, 1, 3))
    assert set(sub.symbol) == {"BBB"} and sub.date.max() <= pd.Timestamp("2024-01-03")
    assert store.read_prices([]).empty
    part = tmp_path / "bucket" / "aqp" / "store" / "prices" / "year=2023" / "part.parquet"
    assert part.exists()
    macro = pd.DataFrame({"V": [1.0, 2.0]}, index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    store.write_macro(macro)
    assert store.read_macro(start=date(2024, 1, 3))["V"].iloc[0] == 2.0
    store.write_sectors(pd.Series({"A": "Tech"}))
    assert store.read_sectors()["A"] == "Tech"
    assert store.max_dates("prices")["AAA"] == df["date"].max()


def test_s3_url_builds_filesystem_with_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_s3(**kw: Any) -> pafs.LocalFileSystem:
        captured.update(kw)
        return pafs.LocalFileSystem()

    monkeypatch.setattr(store_mod.pafs, "S3FileSystem", fake_s3)
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://minio:9000")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "k")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "s")
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    _, base = store_mod.resolve_store_url("s3://aqp/store/")
    assert base == "aqp/store"
    assert captured == {"endpoint_override": "minio:9000", "scheme": "http",
                        "region": "us-east-1", "access_key": "k", "secret_key": "s"}
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-frankfurt-1")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "https://ns.compat.objectstorage.example.com")
    captured.clear()
    store_mod.resolve_store_url("s3://b/p")
    assert captured["endpoint_override"] == "ns.compat.objectstorage.example.com"
    assert captured["scheme"] == "https" and captured["region"] == "eu-frankfurt-1"


def test_real_s3_filesystem_constructs_without_connecting() -> None:
    fs = store_mod.build_s3_filesystem({"AWS_ENDPOINT_URL": "http://localhost:9",
                                        "AWS_ACCESS_KEY_ID": "a", "AWS_SECRET_ACCESS_KEY": "b"})
    assert isinstance(fs, pafs.S3FileSystem)


# ------------------------------------------------------------ incremental
class CountingPrices:
    name = "cnt_px"

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df
        self.calls: list[tuple[list[str], date, date]] = []

    def fetch_prices(self, symbols: Any, start: date, end: date) -> pd.DataFrame:
        self.calls.append((list(symbols), start, end))
        d = self.df
        m = d.symbol.isin(list(symbols)) & (d.date >= pd.Timestamp(start)) & (
            d.date <= pd.Timestamp(end))
        return d[m].reset_index(drop=True)


class CountingMacro(FakeMacro):
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], date]] = []

    def fetch_series(self, series_ids: Any, start: date, end: date) -> pd.DataFrame:
        self.calls.append((list(series_ids), start))
        return super().fetch_series(series_ids, start, end)


class CountingFund(FakeFund):
    def __init__(self) -> None:
        self.calls = 0

    def fetch_fundamentals(self, symbols: Any) -> pd.DataFrame:
        self.calls += 1
        return super().fetch_fundamentals(symbols)


def _svc(tmp_path: Path, px: Any, fund: Any = None, macro: Any = None) -> IngestService:
    cat = Catalog(create_engine(f"sqlite:///{(tmp_path / 'cat.sqlite').as_posix()}"))
    return IngestService(ParquetStore(str(tmp_path / "s")), px, fund or FakeFund(),
                         macro or FakeMacro(), SP500UniverseSource(html="<html></html>"), cat)


def test_incremental_prices_idempotent(tmp_path: Path) -> None:
    full = make_prices(["AAA", "BBB"], n=60)
    px = CountingPrices(full)
    svc = _svc(tmp_path, px)
    dates = full.date.drop_duplicates().reset_index(drop=True)
    svc.ingest_prices(dates[0].date(), dates[29].date(), ["AAA", "BBB"])
    assert len(px.calls) == 1
    svc.ingest_prices(dates[0].date(), dates[29].date(), ["AAA", "BBB"])
    assert len(px.calls) == 1  # nothing missing -> nothing fetched
    # extend the end: only the tail (5 business-day overlap) is requested
    svc.ingest_prices(dates[0].date(), dates[59].date(), ["AAA", "BBB"])
    assert len(px.calls) == 2
    assert px.calls[1][1] == (dates[29] - pd.offsets.BDay(5)).date()
    assert len(svc.store.read_prices()) == len(full)
    # a new symbol is fetched from `start`, existing ones are skipped
    px.df = make_prices(["AAA", "BBB", "CCC"], n=60)
    svc.ingest_prices(dates[0].date(), dates[59].date(), ["AAA", "BBB", "CCC"])
    assert px.calls[2][0] == ["CCC"] and px.calls[2][1] == dates[0].date()
    # full refresh refetches everything from start
    svc.ingest_prices(dates[0].date(), dates[59].date(), ["AAA"], full_refresh=True)
    assert px.calls[3] == (["AAA"], dates[0].date(), dates[59].date())


def test_incremental_macro(tmp_path: Path) -> None:
    macro = CountingMacro()
    svc = _svc(tmp_path, CountingPrices(make_prices(["A"])), macro=macro)
    s, e = date(2024, 1, 2), date(2024, 2, 29)
    assert svc.ingest_macro(s, e, ["VIXCLS"]) > 0
    assert svc.ingest_macro(s, e, ["VIXCLS"]) == 0
    assert len(macro.calls) == 1
    svc.ingest_macro(s, e, ["VIXCLS", "DGS10"])  # only the new series
    assert macro.calls[1] == (["DGS10"], s)
    svc.ingest_macro(s, date(2024, 3, 29), ["VIXCLS"])
    assert macro.calls[2][1] == (pd.Timestamp(e) - pd.offsets.BDay(5)).date()
    svc.ingest_macro(s, e, ["VIXCLS"], full_refresh=True)
    assert macro.calls[3] == (["VIXCLS"], s)


def test_fundamentals_once_per_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fund = CountingFund()
    svc = _svc(tmp_path, CountingPrices(make_prices(["A"])), fund=fund)
    assert svc.ingest_fundamentals(["AAA", "BBB"]) == 4
    assert fund.calls == 1
    assert svc.ingest_fundamentals(["AAA", "BBB"]) == 0  # already fetched today
    assert fund.calls == 1
    assert svc.ingest_fundamentals(["AAA", "BBB", "CCC"]) == 2  # only the new symbol
    assert fund.calls == 2
    assert svc.ingest_fundamentals(["AAA"], force=True) == 2
    assert fund.calls == 3
    real_now = ingest_mod._now()
    monkeypatch.setattr(ingest_mod, "_now", lambda: real_now + pd.Timedelta(days=1))
    assert svc.ingest_fundamentals(["AAA", "BBB"]) == 4  # next day -> refetch
    assert fund.calls == 4


# ----------------------------------------------------------- quality gate
def _dirty() -> pd.DataFrame:
    df = make_prices(["AAA", "BBB", "CCC"], n=30)
    d = df.date.unique()
    df.loc[(df.symbol == "AAA") & (df.date == d[3]), "low"] = -1.0  # non-positive
    m = (df.symbol == "BBB") & (df.date == d[5])
    df.loc[m, ["high", "low"]] = df.loc[m, ["low", "high"]].to_numpy()  # high < low
    m = (df.symbol == "CCC") & (df.date == d[7])
    df.loc[m, "close"] = df.loc[m, "high"] * 1.5  # close outside range
    dup = df.iloc[[20]].copy()
    dup["close"] = dup["high"]  # later duplicate wins
    return pd.concat([df, dup], ignore_index=True)


def test_quality_gate_drops_hard_rows() -> None:
    dirty = _dirty()
    clean, rep = quality_gate(dirty)
    assert not rep.passed
    assert rep.n_dropped == len(dirty) - len(clean) == 4
    assert rep.dropped == {"duplicate_rows": 1, "non_positive_price": 1, "high_lt_low": 1,
                           "close_outside_range": 1}
    assert not clean.duplicated(["date", "symbol"]).any()
    assert (clean[["open", "high", "low", "close", "adj_close"]] > 0).all().all()
    assert (clean["high"] >= clean["low"]).all()
    kept = clean[(clean.symbol == dirty.symbol.iloc[20]) & (clean.date == dirty.date.iloc[20])]
    assert kept["close"].iloc[0] == dirty["close"].iloc[-1]
    clean2, rep2 = quality_gate(make_prices(["X"]))
    assert rep2.passed and rep2.n_dropped == 0 and len(clean2) == 40


def test_quality_gate_keeps_warning_rows(tmp_path: Path) -> None:
    df = make_prices(["AAA"], n=40)
    d = df.date.unique()
    df.loc[df.date.isin(d[10:18]), ["open", "high", "low", "close"]] = 50.0  # stale run
    clean, rep = quality_gate(df)
    assert len(clean) == len(df) and rep.n_dropped == 0
    assert "stale_price" in rep.summary and rep.passed


def test_ingest_does_not_store_hard_rows_and_records_catalog(tmp_path: Path) -> None:
    dirty = _dirty()
    svc = _svc(tmp_path, CountingPrices(dirty))
    rep = svc.ingest_prices(date(2024, 1, 2), date(2024, 3, 1), ["AAA", "BBB", "CCC"])
    assert rep.n_dropped == 4 and not rep.passed
    stored = svc.store.read_prices()
    assert len(stored) == len(dirty) - 4
    assert (stored["low"] > 0).all() and (stored["high"] >= stored["low"]).all()
    rejected = svc.catalog.latest("prices_rejected") if svc.catalog else None
    assert rejected is not None and rejected.rows == 4
