"""S&P 500 membership reconstructed from Wikipedia.

Method: start from today's constituents and walk the change table backwards
(a symbol *added* on D was not a member before D; one *removed* on D was a
member before D). Since 2026 Wikipedia keeps the change table on a separate
page ("Historical components of the S&P 500"); older snapshots had it on the
constituents page, so both layouts are supported. Limitations -- be honest
about survivorship:

* Wikipedia's change table is "selected": early history (pre ~2000) is
  incomplete and some changes (ticker renames, spin-offs) are missing, so
  reconstructed membership is approximate, especially far back.
* Removed names are often delisted/acquired and yfinance frequently has no
  history for them, so panels still under-represent failures even when the
  membership mask says they were in the index.
* Tickers are today's tickers; renamed companies can be mis-identified.
"""

from __future__ import annotations

import io
import time
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from aqp.core.config import get_settings
from aqp.core.errors import DataSourceError
from aqp.core.logging import get_logger

log = get_logger(__name__)

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HISTORY_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"
_FAR_PAST = pd.Timestamp("1900-01-01")
_FAR_FUTURE = pd.Timestamp("2200-01-01")


def _read_tables(html: str) -> list[pd.DataFrame]:
    try:
        return pd.read_html(io.StringIO(html))
    except ValueError as exc:
        raise DataSourceError(f"no tables found in S&P 500 page: {exc}") from exc


def has_changes_table(html: str) -> bool:
    return any(
        isinstance(t.columns, pd.MultiIndex)
        and {"Added", "Removed"} <= {str(c[0]).strip() for c in t.columns}
        for t in _read_tables(html)
    )


def parse_tables(html: str, *extra_html: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (constituents[symbol, sector], changes[date, added, removed]).

    Tables are searched across ``html`` and any ``extra_html`` pages (the change
    table moved to its own Wikipedia page in 2026).
    """
    tables = [t for page in (html, *extra_html) for t in _read_tables(page)]
    cons: pd.DataFrame | None = None
    chg: pd.DataFrame | None = None
    for t in tables:
        if isinstance(t.columns, pd.MultiIndex):
            top = {str(c[0]).strip() for c in t.columns}
            if {"Added", "Removed"} <= top and chg is None:
                chg = t
        elif "Symbol" in t.columns and "GICS Sector" in t.columns and cons is None:
            cons = t
    if cons is None or chg is None:
        raise DataSourceError("could not locate constituents/changes tables")
    c = pd.DataFrame(
        {
            "symbol": cons["Symbol"].astype(str).str.strip().str.upper(),
            "sector": cons["GICS Sector"].astype(str).str.strip(),
        }
    )
    date_col = next(col for col in chg.columns if str(col[0]).strip().startswith("Effective"))
    added_col = next(col for col in chg.columns if str(col[0]).strip() == "Added" and
                     "icker" in str(col[1]))
    rem_col = next(col for col in chg.columns if str(col[0]).strip() == "Removed" and
                   "icker" in str(col[1]))
    ch = pd.DataFrame(
        {
            "date": pd.to_datetime(chg[date_col], errors="coerce"),
            "added": chg[added_col],
            "removed": chg[rem_col],
        }
    ).dropna(subset=["date"])
    for col in ("added", "removed"):
        s = ch[col].astype("string").str.strip().str.upper()
        ch[col] = s.where(s.notna() & (s != "NAN") & (s != ""), None)
    return c, ch.reset_index(drop=True)


def build_intervals(
    current: set[str], changes: pd.DataFrame
) -> pd.DataFrame:
    """Membership intervals [symbol, start, end) from current set + change events."""
    events: dict[str, list[tuple[pd.Timestamp, str]]] = {}
    for dt, added, removed in zip(
        changes["date"], changes["added"], changes["removed"], strict=True
    ):
        d = pd.Timestamp(dt)
        if isinstance(added, str):
            events.setdefault(added, []).append((d, "add"))
        if isinstance(removed, str):
            events.setdefault(removed, []).append((d, "remove"))
    rows: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []
    for sym in sorted(current | set(events)):
        evs = sorted(events.get(sym, []), key=lambda e: e[0])
        member = bool(evs) and evs[0][1] == "remove"  # state before first event
        if not evs:
            member = sym in current
        start = _FAR_PAST if member else None
        for d, kind in evs:
            if kind == "add" and not member:
                member, start = True, d
            elif kind == "remove" and member and start is not None:
                rows.append((sym, start, d))
                member, start = False, None
        if member and start is not None:
            rows.append((sym, start, _FAR_FUTURE))
    return pd.DataFrame(rows, columns=["symbol", "start", "end"])


class SP500UniverseSource:
    name = "sp500_wikipedia"

    def __init__(
        self,
        cache_dir: Path | None = None,
        ttl_hours: float = 24.0,
        client: httpx.Client | None = None,
        html: str | None = None,
    ) -> None:
        settings = get_settings()
        self.cache_dir = cache_dir or (settings.data_dir / "cache" / "sp500")
        self.ttl = ttl_hours * 3600.0
        self._client = client
        self._html = html
        self._parsed: tuple[pd.DataFrame, pd.DataFrame] | None = None

    @retry(
        retry=retry_if_exception_type(httpx.TransportError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, max=10),
        reraise=True,
    )
    def _download(self, url: str) -> str:
        client = self._client or httpx.Client(timeout=30.0, follow_redirects=True)
        try:
            resp = client.get(url, headers={"User-Agent": get_settings().sec_user_agent})
        finally:
            if self._client is None:
                client.close()
        if resp.status_code >= 400:
            raise DataSourceError(f"Wikipedia HTTP {resp.status_code}")
        return resp.text

    def _load_html(self, url: str = WIKI_URL, filename: str = "sp500.html") -> str:
        if self._html is not None and url == WIKI_URL:
            return self._html
        path = self.cache_dir / filename
        if path.exists() and (time.time() - path.stat().st_mtime) < self.ttl:
            return path.read_text(encoding="utf-8")
        text = self._download(url)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
        return text

    def _tables(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        if self._parsed is None:
            main = self._load_html()
            if has_changes_table(main):
                self._parsed = parse_tables(main)
            else:
                history = self._load_html(HISTORY_URL, "sp500_history.html")
                self._parsed = parse_tables(main, history)
        return self._parsed

    def current_symbols(self) -> list[str]:
        return sorted(self._tables()[0]["symbol"].unique())

    def sectors(self) -> pd.Series:
        cons = self._tables()[0].drop_duplicates("symbol")
        return pd.Series(cons["sector"].to_numpy(), index=pd.Index(cons["symbol"]), name="sector")

    def membership(self, start: date, end: date) -> pd.DataFrame:
        """Long [date, symbol] for business days in [start, end]."""
        cons, changes = self._tables()
        intervals = build_intervals(set(cons["symbol"]), changes)
        days = pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end))
        parts: list[pd.DataFrame] = []
        for sym, st, en in zip(
            intervals["symbol"], intervals["start"], intervals["end"], strict=True
        ):
            d = days[(days >= st) & (days < en)]
            if len(d):
                parts.append(pd.DataFrame({"date": d, "symbol": sym}))
        if not parts:
            return pd.DataFrame({"date": pd.DatetimeIndex([]), "symbol": pd.Series(dtype=str)})
        out = pd.concat(parts, ignore_index=True).drop_duplicates()
        return out.sort_values(["date", "symbol"]).reset_index(drop=True)
