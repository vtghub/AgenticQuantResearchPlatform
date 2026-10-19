"""Yahoo Finance daily prices (free, unofficial; survivorship-biased for delisted names)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any

import pandas as pd
import yfinance as yf
from tenacity import retry, stop_after_attempt, wait_exponential

from aqp.core.errors import DataSourceError
from aqp.core.interfaces import PRICE_COLUMNS
from aqp.core.logging import get_logger

log = get_logger(__name__)

_FIELD_MAP = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}


def to_yahoo(symbol: str) -> str:
    """BRK.B -> BRK-B (Yahoo's convention)."""
    return symbol.replace(".", "-")


def from_yahoo(ticker: str, originals: dict[str, str]) -> str:
    """Map a Yahoo ticker back to the caller's symbol."""
    return originals.get(ticker, ticker)


class YFinancePriceSource:
    name = "yfinance"

    def __init__(self, chunk_size: int = 50, retries: int = 3) -> None:
        self.chunk_size = chunk_size
        self.retries = retries

    def _download(self, tickers: list[str], start: date, end: date) -> pd.DataFrame:
        @retry(
            stop=stop_after_attempt(self.retries),
            wait=wait_exponential(multiplier=1, max=20),
            reraise=True,
        )
        def _go() -> Any:
            return yf.download(
                tickers,
                start=start.isoformat(),
                end=(end + timedelta(days=1)).isoformat(),  # yfinance end is exclusive
                auto_adjust=False,
                actions=False,
                group_by="ticker",
                threads=True,
                progress=False,
            )

        out = _go()
        if not isinstance(out, pd.DataFrame):
            raise DataSourceError("yfinance returned a non-DataFrame result")
        return out

    @staticmethod
    def _to_long(raw: pd.DataFrame, tickers: list[str], originals: dict[str, str]) -> pd.DataFrame:
        if raw.empty:
            return pd.DataFrame(columns=PRICE_COLUMNS)
        frames: list[pd.DataFrame] = []
        if isinstance(raw.columns, pd.MultiIndex):
            level0 = list(raw.columns.get_level_values(0).unique())
            if set(level0) & set(_FIELD_MAP):  # (field, ticker) layout
                raw = raw.swaplevel(axis=1)
            for tk in raw.columns.get_level_values(0).unique():
                sub = raw[tk].copy()
                sub["symbol"] = from_yahoo(str(tk), originals)
                frames.append(sub)
        else:  # single ticker, flat columns
            sub = raw.copy()
            sub["symbol"] = from_yahoo(tickers[0], originals)
            frames.append(sub)
        df = pd.concat(frames)
        df.index.name = "date"
        df = df.reset_index().rename(columns=_FIELD_MAP)
        for c in _FIELD_MAP.values():
            if c not in df.columns:
                df[c] = float("nan")
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        num = list(_FIELD_MAP.values())
        df[num] = df[num].apply(pd.to_numeric, errors="coerce").astype(float)
        df = df.dropna(subset=num, how="all")
        return df[PRICE_COLUMNS]

    def fetch_prices(self, symbols: Sequence[str], start: date, end: date) -> pd.DataFrame:
        originals = {to_yahoo(s): s for s in symbols}
        tickers = list(originals)
        parts: list[pd.DataFrame] = []
        for i in range(0, len(tickers), self.chunk_size):
            chunk = tickers[i : i + self.chunk_size]
            raw = self._download(chunk, start, end)
            part = self._to_long(raw, chunk, originals)
            missing = set(chunk) - {to_yahoo(s) for s in part["symbol"].unique()}
            if missing:
                log.warning("yfinance.missing_symbols", n=len(missing), sample=sorted(missing)[:5])
            parts.append(part)
        parts = [p for p in parts if not p.empty]
        if not parts:
            raise DataSourceError(f"yfinance returned no data for {len(symbols)} symbols")
        out = pd.concat(parts, ignore_index=True)
        return out.sort_values(["symbol", "date"]).reset_index(drop=True)[PRICE_COLUMNS]
