"""SEC EDGAR fundamentals via the XBRL ``companyfacts`` API.

PIT: every fact carries the SEC ``filed`` date, which is when the filing became
public. We never use period end for availability. Restatements appear as extra
rows with later ``filed`` dates, so as-of joins naturally see the originally
reported value until the restatement is filed (``fundamentals.py`` keeps the
latest filed value per period as of each date).
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from aqp.core.config import get_settings
from aqp.core.errors import DataSourceError
from aqp.core.interfaces import FUNDAMENTAL_COLUMNS
from aqp.core.logging import get_logger

log = get_logger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# canonical name -> ordered list of (taxonomy, tag, unit); earlier tags win on duplicates
CONCEPT_MAP: dict[str, list[tuple[str, str, str]]] = {
    "total_assets": [("us-gaap", "Assets", "USD")],
    "total_liabilities": [("us-gaap", "Liabilities", "USD")],
    "equity": [("us-gaap", "StockholdersEquity", "USD")],
    "net_income": [("us-gaap", "NetIncomeLoss", "USD")],
    "revenue": [
        ("us-gaap", "Revenues", "USD"),
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax", "USD"),
        ("us-gaap", "SalesRevenueNet", "USD"),
    ],
    "gross_profit": [("us-gaap", "GrossProfit", "USD")],
    "operating_income": [("us-gaap", "OperatingIncomeLoss", "USD")],
    "cfo": [("us-gaap", "NetCashProvidedByUsedInOperatingActivities", "USD")],
    "cash": [("us-gaap", "CashAndCashEquivalentsAtCarryingValue", "USD")],
    "shares_outstanding": [
        ("dei", "EntityCommonStockSharesOutstanding", "shares"),
        ("us-gaap", "CommonStockSharesOutstanding", "shares"),
    ],
}
FLOW_CONCEPTS = {"net_income", "revenue", "gross_profit", "operating_income", "cfo"}
_FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A"}
_PERIODS = {"FY", "Q1", "Q2", "Q3", "Q4"}


class _Throttle:
    def __init__(self, per_second: float) -> None:
        self.min_interval = 1.0 / per_second
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = self._last + self.min_interval - now
            if delay > 0:
                time.sleep(delay)
            self._last = time.monotonic()


def parse_company_facts(symbol: str, payload: dict[str, Any]) -> pd.DataFrame:
    """Flatten one companyfacts JSON into FUNDAMENTAL_COLUMNS rows."""
    facts = payload.get("facts", {})
    rows: list[dict[str, Any]] = []
    for canon, specs in CONCEPT_MAP.items():
        seen: set[tuple[str, str, str]] = set()
        for taxonomy, tag, unit in specs:
            entries = facts.get(taxonomy, {}).get(tag, {}).get("units", {}).get(unit, [])
            for e in entries:
                form, fp = e.get("form"), e.get("fp")
                if form not in _FORMS or fp not in _PERIODS or "filed" not in e:
                    continue
                if canon in FLOW_CONCEPTS:
                    if "start" not in e:
                        continue
                    days = (pd.Timestamp(e["end"]) - pd.Timestamp(e["start"])).days
                    ok = (330 <= days <= 400) if fp == "FY" else (60 <= days <= 120)
                    if not ok:  # drops YTD / cumulative duplicates in 10-Qs
                        continue
                key = (e["end"], e["filed"], fp)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(
                    {
                        "symbol": symbol,
                        "concept": canon,
                        "period_end": e["end"],
                        "filed": e["filed"],
                        "value": float(e["val"]),
                        "form": form,
                        "fiscal_period": fp,
                    }
                )
    if not rows:
        return pd.DataFrame(columns=FUNDAMENTAL_COLUMNS)
    df = pd.DataFrame(rows)
    df["period_end"] = pd.to_datetime(df["period_end"])
    df["filed"] = pd.to_datetime(df["filed"])
    out = df[FUNDAMENTAL_COLUMNS].sort_values(["symbol", "concept", "filed"])
    return out.reset_index(drop=True)


class EdgarFundamentalsSource:
    name = "edgar"

    def __init__(
        self,
        cache_dir: Path | None = None,
        ttl_hours: float = 24.0,
        user_agent: str | None = None,
        client: httpx.Client | None = None,
        max_rps: float = 8.0,
    ) -> None:
        settings = get_settings()
        self.cache_dir = cache_dir or (settings.data_dir / "cache" / "edgar")
        self.ttl = ttl_hours * 3600.0
        self.user_agent = user_agent or settings.sec_user_agent
        self._client = client
        self._throttle = _Throttle(max_rps)
        self._cik_map: dict[str, int] | None = None

    # ------------------------------------------------------------------ http
    def _get_json(self, url: str, cache_name: str) -> Any:
        path = self.cache_dir / cache_name
        if path.exists() and (time.time() - path.stat().st_mtime) < self.ttl:
            return json.loads(path.read_text(encoding="utf-8"))
        data = self._fetch(url)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)
        return data

    @retry(
        retry=retry_if_exception_type(httpx.TransportError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, max=10),
        reraise=True,
    )
    def _fetch(self, url: str) -> Any:
        self._throttle.wait()
        client = self._client or httpx.Client(timeout=30.0)
        try:
            resp = client.get(url, headers={"User-Agent": self.user_agent})
        finally:
            if self._client is None:
                client.close()
        if resp.status_code >= 400:
            raise DataSourceError(f"EDGAR HTTP {resp.status_code} for {url}")
        return resp.json()

    # -------------------------------------------------------------- mapping
    def cik_map(self) -> dict[str, int]:
        if self._cik_map is None:
            raw = self._get_json(TICKERS_URL, "company_tickers.json")
            self._cik_map = {str(v["ticker"]).upper(): int(v["cik_str"]) for v in raw.values()}
        return self._cik_map

    def fetch_fundamentals(self, symbols: Sequence[str]) -> pd.DataFrame:
        ciks = self.cik_map()
        frames: list[pd.DataFrame] = []
        for sym in symbols:
            cik = ciks.get(sym.upper()) or ciks.get(sym.upper().replace(".", "-"))
            if cik is None:
                log.warning("edgar.unknown_ticker", symbol=sym)
                continue
            try:
                payload = self._get_json(FACTS_URL.format(cik=cik), f"facts_{cik:010d}.json")
            except DataSourceError as exc:
                log.warning("edgar.facts_failed", symbol=sym, error=str(exc))
                continue
            frames.append(parse_company_facts(sym, payload))
        frames = [f for f in frames if not f.empty]
        if not frames:
            return pd.DataFrame(columns=FUNDAMENTAL_COLUMNS)
        return pd.concat(frames, ignore_index=True)
