"""Local Parquet store, read through DuckDB.

Layout under ``root``::

    prices/year=2024/part.parquet      long PRICE_COLUMNS, upserted on (date, symbol)
    fundamentals/part.parquet          upserted on (symbol, concept, period_end, filed)
    macro/part.parquet                 long [date, series, value]
    membership/year=2024/part.parquet  long [date, symbol]
    sectors/part.parquet               [symbol, sector]

Writes are atomic (temp file + ``os.replace``). Remote (fsspec) URLs are not
supported yet; ``ParquetStore`` raises ``ConfigError`` for them.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from aqp.core.config import get_settings
from aqp.core.errors import ConfigError, DataError
from aqp.core.interfaces import FUNDAMENTAL_COLUMNS, PRICE_COLUMNS
from aqp.core.logging import get_logger

log = get_logger(__name__)

_FUND_KEY = ["symbol", "concept", "period_end", "filed"]


def _atomic_write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


class ParquetStore:
    def __init__(self, root: str | None = None) -> None:
        root = root or get_settings().store_root
        if "://" in root:
            raise ConfigError(f"remote store URLs are not supported yet: {root}")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- helpers
    def _glob(self, dataset: str) -> str:
        return (self.root / dataset / "**" / "*.parquet").as_posix()

    def has(self, dataset: str) -> bool:
        return any((self.root / dataset).rglob("*.parquet"))

    def _query(self, dataset: str, where: list[str], params: list[object]) -> pd.DataFrame:
        if not self.has(dataset):
            return pd.DataFrame()
        sql = "SELECT * FROM read_parquet(?, hive_partitioning=false, union_by_name=true)"
        if where:
            sql += " WHERE " + " AND ".join(where)
        con = duckdb.connect()
        try:
            return con.execute(sql, [self._glob(dataset), *params]).df()
        finally:
            con.close()

    @staticmethod
    def _filters(
        symbols: Sequence[str] | None,
        start: date | pd.Timestamp | None,
        end: date | pd.Timestamp | None,
        date_col: str = "date",
        symbol_col: str = "symbol",
    ) -> tuple[list[str], list[object]]:
        where: list[str] = []
        params: list[object] = []
        if start is not None:
            where.append(f"{date_col} >= CAST(? AS TIMESTAMP)")
            params.append(pd.Timestamp(start).isoformat())
        if end is not None:
            where.append(f"{date_col} <= CAST(? AS TIMESTAMP)")
            params.append(pd.Timestamp(end).isoformat())
        if symbols is not None:
            if len(symbols) == 0:
                where.append("1=0")
            else:
                marks = ",".join("?" for _ in symbols)
                where.append(f"{symbol_col} IN ({marks})")
                params.extend(symbols)
        return where, params

    def _upsert_by_year(
        self, dataset: str, new: pd.DataFrame, key: list[str], date_col: str = "date"
    ) -> int:
        years = new[date_col].dt.year
        for year, part in new.groupby(years):
            path = self.root / dataset / f"year={year}" / "part.parquet"
            merged = pd.concat([pd.read_parquet(path), part], ignore_index=True) if (
                path.exists()
            ) else part
            merged = merged.drop_duplicates(key, keep="last").sort_values(key)
            _atomic_write(merged.reset_index(drop=True), path)
        return len(new)

    # ----------------------------------------------------------------- prices
    def write_prices(self, df: pd.DataFrame) -> int:
        missing = set(PRICE_COLUMNS) - set(df.columns)
        if missing:
            raise DataError(f"prices missing columns: {sorted(missing)}")
        if df.empty:
            return 0
        new = df[PRICE_COLUMNS].copy()
        new["date"] = pd.to_datetime(new["date"]).dt.tz_localize(None).dt.normalize()
        new["symbol"] = new["symbol"].astype(str)
        return self._upsert_by_year("prices", new, ["date", "symbol"])

    def read_prices(
        self,
        symbols: Sequence[str] | None = None,
        start: date | pd.Timestamp | None = None,
        end: date | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        where, params = self._filters(symbols, start, end)
        df = self._query("prices", where, params)
        if df.empty:
            return pd.DataFrame(columns=PRICE_COLUMNS)
        df["date"] = pd.to_datetime(df["date"])
        return df[PRICE_COLUMNS].sort_values(["symbol", "date"]).reset_index(drop=True)

    # ------------------------------------------------------------ fundamentals
    def write_fundamentals(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        new = df[FUNDAMENTAL_COLUMNS].copy()
        for c in ("period_end", "filed"):
            new[c] = pd.to_datetime(new[c]).dt.tz_localize(None).dt.normalize()
        path = self.root / "fundamentals" / "part.parquet"
        if path.exists():
            new = pd.concat([pd.read_parquet(path), new], ignore_index=True)
        new = new.drop_duplicates(_FUND_KEY, keep="last").sort_values(_FUND_KEY)
        _atomic_write(new.reset_index(drop=True), path)
        return len(df)

    def read_fundamentals(self, symbols: Sequence[str] | None = None) -> pd.DataFrame:
        where, params = self._filters(symbols, None, None)
        df = self._query("fundamentals", where, params)
        if df.empty:
            return pd.DataFrame(columns=FUNDAMENTAL_COLUMNS)
        for c in ("period_end", "filed"):
            df[c] = pd.to_datetime(df[c])
        return df[FUNDAMENTAL_COLUMNS].reset_index(drop=True)

    # ------------------------------------------------------------------ macro
    def write_macro(self, wide: pd.DataFrame) -> int:
        """Store a wide macro frame (index=date, cols=series) as long rows."""
        if wide.empty:
            return 0
        long = (
            wide.rename_axis("date")
            .reset_index()
            .melt(id_vars="date", var_name="series", value_name="value")
            .dropna(subset=["value"])
        )
        long["date"] = pd.to_datetime(long["date"]).dt.tz_localize(None).dt.normalize()
        long["series"] = long["series"].astype(str)
        path = self.root / "macro" / "part.parquet"
        if path.exists():
            long = pd.concat([pd.read_parquet(path), long], ignore_index=True)
        long = long.drop_duplicates(["date", "series"], keep="last").sort_values(["date", "series"])
        _atomic_write(long.reset_index(drop=True), path)
        return len(long)

    def read_macro(
        self,
        series: Sequence[str] | None = None,
        start: date | pd.Timestamp | None = None,
        end: date | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        where, params = self._filters(series, start, end, symbol_col="series")
        df = self._query("macro", where, params)
        if df.empty:
            return pd.DataFrame()
        df["date"] = pd.to_datetime(df["date"])
        wide = df.pivot(index="date", columns="series", values="value").sort_index()
        wide.columns.name = None
        return wide.astype(float)

    # ------------------------------------------------------------- membership
    def write_membership(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        new = df[["date", "symbol"]].copy()
        new["date"] = pd.to_datetime(new["date"]).dt.tz_localize(None).dt.normalize()
        return self._upsert_by_year("membership", new, ["date", "symbol"])

    def read_membership(
        self,
        start: date | pd.Timestamp | None = None,
        end: date | pd.Timestamp | None = None,
        symbols: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        where, params = self._filters(symbols, start, end)
        df = self._query("membership", where, params)
        if df.empty:
            return pd.DataFrame({"date": pd.DatetimeIndex([]), "symbol": pd.Series(dtype=str)})
        df["date"] = pd.to_datetime(df["date"])
        return df[["date", "symbol"]].sort_values(["date", "symbol"]).reset_index(drop=True)

    # ---------------------------------------------------------------- sectors
    def write_sectors(self, sectors: pd.Series) -> int:
        if sectors.empty:
            return 0
        df = pd.DataFrame({"symbol": sectors.index.astype(str), "sector": sectors.to_numpy()})
        path = self.root / "sectors" / "part.parquet"
        if path.exists():
            df = pd.concat([pd.read_parquet(path), df], ignore_index=True)
        df = df.drop_duplicates("symbol", keep="last").sort_values("symbol")
        _atomic_write(df.reset_index(drop=True), path)
        return len(sectors)

    def read_sectors(self) -> pd.Series:
        df = self._query("sectors", [], [])
        if df.empty:
            return pd.Series(dtype=str, name="sector")
        return pd.Series(df["sector"].to_numpy(), index=pd.Index(df["symbol"]), name="sector")
