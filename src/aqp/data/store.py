"""Parquet store on a local directory or an S3-compatible object store (pyarrow.fs).

Layout under ``root``::

    prices/year=2024/part.parquet      long PRICE_COLUMNS, upserted on (date, symbol)
    fundamentals/part.parquet          upserted on (symbol, concept, period_end, filed)
    macro/part.parquet                 long [date, series, value]
    membership/year=2024/part.parquet  long [date, symbol]
    sectors/part.parquet               [symbol, sector]

``root`` is a local path or ``s3://bucket/prefix`` (MinIO, OCI Object Storage S3
compatibility, Cloudflare R2, AWS). S3 settings come from the environment:
``AWS_ENDPOINT_URL`` / ``FSSPEC_S3_ENDPOINT_URL``, ``AWS_ACCESS_KEY_ID``,
``AWS_SECRET_ACCESS_KEY``, ``AWS_SESSION_TOKEN``, ``AWS_DEFAULT_REGION``.

Reads go through ``pyarrow.dataset`` (one code path for every backend). Local writes
are atomic (temp file + ``os.replace``); on S3 a PUT is atomic per object, so the part
file is written straight to its final key. Writes are read-modify-write per part file
and assume a single writer.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from urllib.parse import unquote, urlparse

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as pafs
import pyarrow.parquet as pq

from aqp.core.config import get_settings
from aqp.core.errors import ConfigError, DataError
from aqp.core.interfaces import FUNDAMENTAL_COLUMNS, PRICE_COLUMNS
from aqp.core.logging import get_logger

log = get_logger(__name__)

_FUND_KEY = ["symbol", "concept", "period_end", "filed"]
_S3_SCHEMES = ("s3", "s3a")


def build_s3_filesystem(env: Mapping[str, str] | None = None) -> pafs.S3FileSystem:
    """S3FileSystem honouring endpoint override / region / static keys from the environment.

    Constructing the filesystem does not connect. A custom endpoint (MinIO, OCI, R2) without a
    region defaults to ``us-east-1``: those services ignore it but the SDK needs one.
    """
    e = os.environ if env is None else env
    kwargs: dict[str, str] = {}
    endpoint = e.get("AWS_ENDPOINT_URL") or e.get("FSSPEC_S3_ENDPOINT_URL")
    if endpoint:
        parsed = urlparse(endpoint if "://" in endpoint else f"https://{endpoint}")
        kwargs["endpoint_override"] = parsed.netloc
        kwargs["scheme"] = parsed.scheme or "https"
    region = e.get("AWS_DEFAULT_REGION") or e.get("AWS_REGION")
    if region:
        kwargs["region"] = region
    elif endpoint:
        kwargs["region"] = "us-east-1"
    key, secret = e.get("AWS_ACCESS_KEY_ID"), e.get("AWS_SECRET_ACCESS_KEY")
    if key and secret:
        kwargs["access_key"] = key
        kwargs["secret_key"] = secret
        token = e.get("AWS_SESSION_TOKEN")
        if token:
            kwargs["session_token"] = token
    return pafs.S3FileSystem(**kwargs)


def resolve_store_url(url: str) -> tuple[pafs.FileSystem, str]:
    """Map a store URL / path to ``(filesystem, path within it)``."""
    if "://" not in url:
        return pafs.LocalFileSystem(), Path(url).expanduser().resolve().as_posix()
    parsed = urlparse(url)
    if parsed.scheme in _S3_SCHEMES:
        if not parsed.netloc:
            raise ConfigError(f"store URL has no bucket: {url}")
        base = f"{parsed.netloc}/{parsed.path.strip('/')}".rstrip("/")
        return build_s3_filesystem(), base
    if parsed.scheme == "file":
        return pafs.LocalFileSystem(), Path(unquote(parsed.path).lstrip("/")).resolve().as_posix()
    try:
        fs, path = pafs.FileSystem.from_uri(url)
    except (pa.ArrowException, ValueError) as exc:
        raise ConfigError(f"unsupported store URL {url!r}: {exc}") from exc
    return fs, str(path).rstrip("/")


class ParquetStore:
    def __init__(self, root: str | None = None, filesystem: pafs.FileSystem | None = None) -> None:
        """``root``: path or URL (default from settings). ``filesystem``: inject a pyarrow
        filesystem (tests, custom backends); ``root`` is then a path *inside* it."""
        root = root or get_settings().store_root
        if filesystem is None:
            self.fs, self.root = resolve_store_url(root)
        else:
            self.fs, self.root = filesystem, root.strip("/")
        self._local = isinstance(self.fs, pafs.LocalFileSystem)
        if self._local:
            Path(self.root).mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- helpers
    def _path(self, *parts: str) -> str:
        return "/".join([self.root, *parts])

    def _files(self, dataset: str) -> list[str]:
        sel = pafs.FileSelector(self._path(dataset), recursive=True, allow_not_found=True)
        return sorted(
            i.path
            for i in self.fs.get_file_info(sel)
            if i.type == pafs.FileType.File and i.path.endswith(".parquet")
        )

    def has(self, dataset: str) -> bool:
        return bool(self._files(dataset))

    def _exists(self, path: str) -> bool:
        return bool(self.fs.get_file_info(path).type == pafs.FileType.File)

    def _read_file(self, path: str) -> pd.DataFrame:
        df: pd.DataFrame = pq.read_table(path, filesystem=self.fs).to_pandas()
        return df

    def _write_file(self, df: pd.DataFrame, path: str) -> None:
        table = pa.Table.from_pandas(df, preserve_index=False)
        if self._local:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            tmp = f"{path}.tmp{os.getpid()}"
            pq.write_table(table, tmp, filesystem=self.fs)
            os.replace(tmp, path)
        else:  # object stores: PUT is atomic per key
            if not isinstance(self.fs, pafs.S3FileSystem):  # S3 has no real directories
                self.fs.create_dir(path.rsplit("/", 1)[0], recursive=True)
            pq.write_table(table, path, filesystem=self.fs)

    def _merge(self, path: str, new: pd.DataFrame) -> pd.DataFrame:
        if self._exists(path):
            merged: pd.DataFrame = pd.concat([self._read_file(path), new], ignore_index=True)
            return merged
        return new

    def _query(
        self,
        dataset: str,
        symbols: Sequence[str] | None = None,
        start: date | pd.Timestamp | None = None,
        end: date | pd.Timestamp | None = None,
        *,
        symbol_col: str = "symbol",
        columns: list[str] | None = None,
    ) -> pd.DataFrame:
        files = self._files(dataset)
        if not files or (symbols is not None and len(symbols) == 0):
            return pd.DataFrame()
        dset = ds.dataset(files, filesystem=self.fs, format="parquet")
        exprs: list[ds.Expression] = []
        if start is not None or end is not None:
            dtype = dset.schema.field("date").type
            if start is not None:
                lo = pa.scalar(pd.Timestamp(start).to_pydatetime(), dtype)
                exprs.append(ds.field("date") >= lo)
            if end is not None:
                hi = pa.scalar(pd.Timestamp(end).to_pydatetime(), dtype)
                exprs.append(ds.field("date") <= hi)
        if symbols is not None:
            exprs.append(ds.field(symbol_col).isin([str(s) for s in symbols]))
        flt: ds.Expression | None = None
        for x in exprs:
            flt = x if flt is None else flt & x
        out: pd.DataFrame = dset.to_table(columns=columns, filter=flt).to_pandas()
        return out

    def max_dates(self, dataset: str, key_col: str = "symbol") -> pd.Series:
        """Latest stored ``date`` per ``key_col`` (empty Series if the dataset is empty)."""
        df = self._query(dataset, columns=[key_col, "date"], symbol_col=key_col)
        if df.empty:
            return pd.Series(dtype="datetime64[ns]")
        return pd.to_datetime(df["date"]).groupby(df[key_col].astype(str)).max()

    def _upsert_by_year(
        self, dataset: str, new: pd.DataFrame, key: list[str], date_col: str = "date"
    ) -> int:
        years = new[date_col].dt.year
        for year, part in new.groupby(years):
            path = self._path(dataset, f"year={year}", "part.parquet")
            merged = self._merge(path, part)
            merged = merged.drop_duplicates(key, keep="last").sort_values(key)
            self._write_file(merged.reset_index(drop=True), path)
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
        df = self._query("prices", symbols, start, end)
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
        path = self._path("fundamentals", "part.parquet")
        new = self._merge(path, new)
        new = new.drop_duplicates(_FUND_KEY, keep="last").sort_values(_FUND_KEY)
        self._write_file(new.reset_index(drop=True), path)
        return len(df)

    def read_fundamentals(self, symbols: Sequence[str] | None = None) -> pd.DataFrame:
        df = self._query("fundamentals", symbols)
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
        path = self._path("macro", "part.parquet")
        long = self._merge(path, long)
        long = long.drop_duplicates(["date", "series"], keep="last").sort_values(["date", "series"])
        self._write_file(long.reset_index(drop=True), path)
        return len(long)

    def read_macro(
        self,
        series: Sequence[str] | None = None,
        start: date | pd.Timestamp | None = None,
        end: date | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        df = self._query("macro", series, start, end, symbol_col="series")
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
        df = self._query("membership", symbols, start, end)
        if df.empty:
            return pd.DataFrame({"date": pd.DatetimeIndex([]), "symbol": pd.Series(dtype=str)})
        df["date"] = pd.to_datetime(df["date"])
        return df[["date", "symbol"]].sort_values(["date", "symbol"]).reset_index(drop=True)

    # ---------------------------------------------------------------- sectors
    def write_sectors(self, sectors: pd.Series) -> int:
        if sectors.empty:
            return 0
        df = pd.DataFrame({"symbol": sectors.index.astype(str), "sector": sectors.to_numpy()})
        path = self._path("sectors", "part.parquet")
        df = self._merge(path, df)
        df = df.drop_duplicates("symbol", keep="last").sort_values("symbol")
        self._write_file(df.reset_index(drop=True), path)
        return len(sectors)

    def read_sectors(self) -> pd.Series:
        df = self._query("sectors")
        if df.empty:
            return pd.Series(dtype=str, name="sector")
        return pd.Series(df["sector"].to_numpy(), index=pd.Index(df["symbol"]), name="sector")
