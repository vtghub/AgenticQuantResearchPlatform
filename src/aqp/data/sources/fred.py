"""FRED macro series.

PIT limitation: the keyless CSV / observations endpoints return the *latest
revised* values. Most default series (VIX, Treasury yields, spreads, fed funds)
are market data that are essentially never revised, so we only apply a
1-business-day publication lag (an observation dated D is usable from D+1).
True vintage data (ALFRED ``realtime_start``) is a known limitation; do not use
this source for revised series (GDP, payrolls, CPI) without vintages.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from datetime import date
from typing import Any

import httpx
import pandas as pd
from pandas.tseries.offsets import BDay
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from aqp.core.config import get_settings
from aqp.core.errors import DataSourceError

CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
API_URL = "https://api.stlouisfed.org/fred/series/observations"
DEFAULT_SERIES = ("VIXCLS", "DGS10", "DGS2", "T10Y2Y", "BAMLH0A0HYM2", "DFF")


def parse_fred_csv(text: str, series_id: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text))
    if df.shape[1] < 2:
        raise DataSourceError(f"unexpected FRED CSV for {series_id}")
    dates = pd.to_datetime(df.iloc[:, 0])
    vals = pd.to_numeric(df.iloc[:, 1], errors="coerce")  # '.' = missing
    return pd.Series(vals.to_numpy(), index=pd.DatetimeIndex(dates), name=series_id).dropna()


def apply_publication_lag(s: pd.Series, lag_bdays: int = 1) -> pd.Series:
    """Move each observation to ``date + lag`` business days (when it is usable)."""
    out = s.copy()
    out.index = pd.DatetimeIndex(out.index) + BDay(lag_bdays)
    return out[~out.index.duplicated(keep="last")]


class FredMacroSource:
    name = "fred"

    def __init__(self, client: httpx.Client | None = None, lag_bdays: int = 1) -> None:
        self._client = client
        self.lag_bdays = lag_bdays

    @retry(
        retry=retry_if_exception_type(httpx.TransportError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, max=10),
        reraise=True,
    )
    def _get(self, url: str, params: dict[str, Any]) -> httpx.Response:
        client = self._client or httpx.Client(timeout=30.0, follow_redirects=True)
        try:
            return client.get(url, params=params)
        finally:
            if self._client is None:
                client.close()

    def _fetch_one(self, sid: str) -> pd.Series:
        key = get_settings().fred_api_key
        if key is not None:
            resp = self._get(
                API_URL,
                {"series_id": sid, "api_key": key.get_secret_value(), "file_type": "json"},
            )
            if resp.status_code >= 400:
                raise DataSourceError(f"FRED API HTTP {resp.status_code} for {sid}")
            obs = resp.json().get("observations", [])
            if not obs:
                return pd.Series(dtype=float, name=sid)
            df = pd.DataFrame(obs)
            vals = pd.to_numeric(df["value"], errors="coerce")
            return pd.Series(
                vals.to_numpy(), index=pd.DatetimeIndex(pd.to_datetime(df["date"])), name=sid
            ).dropna()
        resp = self._get(CSV_URL, {"id": sid})
        if resp.status_code >= 400:
            raise DataSourceError(f"FRED HTTP {resp.status_code} for {sid}")
        return parse_fred_csv(resp.text, sid)

    def fetch_series(self, series_ids: Sequence[str], start: date, end: date) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for sid in series_ids:
            s = apply_publication_lag(self._fetch_one(sid), self.lag_bdays)
            cols[sid] = s.loc[pd.Timestamp(start) : pd.Timestamp(end)]
        if not cols:
            raise DataSourceError("no FRED series requested")
        out = pd.DataFrame(cols).sort_index()
        out.index.name = "date"
        return out
