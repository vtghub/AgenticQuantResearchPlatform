"""Ingestion orchestration and panel loading."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime

import pandas as pd

from aqp.core.errors import DataError
from aqp.core.interfaces import (
    PRICE_COLUMNS,
    FundamentalsSource,
    MacroSource,
    PriceSource,
    UniverseSource,
)
from aqp.core.logging import get_logger
from aqp.core.panel import PanelData
from aqp.data.catalog import Catalog, frame_checksum
from aqp.data.fundamentals import align_fundamentals_pit
from aqp.data.quality import QualityReport, quality_gate
from aqp.data.sources.fred import DEFAULT_SERIES
from aqp.data.store import ParquetStore

log = get_logger(__name__)

OVERLAP = pd.offsets.BDay(5)  # re-pull this much history to catch late corrections


def _now() -> datetime:
    """Naive UTC now (patched in tests)."""
    return datetime.now(UTC).replace(tzinfo=None)


_PRICE_FIELDS = ["open", "high", "low", "close", "adj_close", "volume"]


class IngestService:
    def __init__(  # noqa: PLR0917
        self,
        store: ParquetStore,
        price_source: PriceSource,
        fundamentals_source: FundamentalsSource,
        macro_source: MacroSource,
        universe_source: UniverseSource,
        catalog: Catalog | None = None,
    ) -> None:
        self.store = store
        self.price_source = price_source
        self.fundamentals_source = fundamentals_source
        self.macro_source = macro_source
        self.universe_source = universe_source
        self.catalog = catalog

    def _record(self, dataset: str, key: str, df: pd.DataFrame, source: str) -> None:
        if self.catalog is not None:
            self.catalog.record(dataset, key, len(df), frame_checksum(df), source)

    # --------------------------------------------------------------- universe
    def ingest_universe(self, start: date, end: date) -> int:
        members = self.universe_source.membership(start, end)
        self.store.write_membership(members)
        self.store.write_sectors(self.universe_source.sectors())
        self._record("membership", f"{start}:{end}", members, self.universe_source.name)
        log.info("ingest.universe", rows=len(members))
        return len(members)

    def _universe_symbols(self, start: date, end: date) -> list[str]:
        m = self.store.read_membership(start, end)
        if m.empty:
            self.ingest_universe(start, end)
            m = self.store.read_membership(start, end)
        return sorted(m["symbol"].unique())

    # --------------------------------------------------------- incremental plan
    @staticmethod
    def _plan(
        keys: Sequence[str], stored_max: pd.Series, start: date, end: date, full_refresh: bool
    ) -> dict[pd.Timestamp, list[str]]:
        """Group keys by the start date to fetch from (keys already covered up to ``end`` skip).

        Incremental: ``max(start, stored_max - 5 business days)`` so late corrections to the
        most recent bars are re-pulled; keys with no stored data fetch from ``start``.
        """
        s0, e0 = pd.Timestamp(start), pd.Timestamp(end)
        plan: dict[pd.Timestamp, list[str]] = {}
        for k in keys:
            last = None if full_refresh or k not in stored_max.index else stored_max[k]
            if last is None or pd.isna(last):
                frm = s0
            elif last >= e0:
                continue  # nothing missing
            else:
                frm = max(s0, last - OVERLAP)
            plan.setdefault(frm, []).append(k)
        return plan

    # ----------------------------------------------------------------- prices
    def ingest_prices(
        self,
        start: date,
        end: date,
        symbols: Sequence[str] | None = None,
        full_refresh: bool = False,
    ) -> QualityReport:
        """Fetch only missing ranges per symbol, gate on quality, store the clean rows.

        Hard-issue rows are dropped (counts in the report and catalog); warnings are stored.
        Only forward extension is incremental: to backfill before a symbol's stored history
        use ``full_refresh=True``.
        """
        syms = list(symbols) if symbols is not None else self._universe_symbols(start, end)
        stored = pd.Series(dtype="datetime64[ns]")
        if not full_refresh:
            stored = self.store.max_dates("prices")
        plan = self._plan(syms, stored, start, end, full_refresh)
        frames = [
            self.price_source.fetch_prices(group, frm.date(), end)
            for frm, group in sorted(plan.items())
        ]
        frames = [f for f in frames if not f.empty]
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PRICE_COLUMNS)
        clean, report = quality_gate(df)
        for issue in report.issues[:50]:
            log.warning("quality.issue", **issue.model_dump())
        log.info("ingest.prices", fetched=len(df), stored=len(clean), dropped=report.n_dropped,
                 skipped_symbols=len(syms) - sum(len(g) for g in plan.values()),
                 passed=report.passed, summary=report.summary)
        if report.n_dropped and self.catalog is not None:
            counts = pd.DataFrame(
                {"check": list(report.dropped), "n": list(report.dropped.values())}
            )
            self.catalog.record("prices_rejected", f"{start}:{end}", report.n_dropped,
                                frame_checksum(counts), self.price_source.name)
        if clean.empty:
            return report
        self.store.write_prices(clean)
        years = pd.to_datetime(clean["date"]).dt.year
        for year, chunk in clean.groupby(years):
            self._record("prices", str(year), chunk, self.price_source.name)
        return report

    # ----------------------------------------------------------- fundamentals
    def ingest_fundamentals(
        self, symbols: Sequence[str] | None = None, force: bool = False
    ) -> int:
        """Refetch each symbol at most once per (UTC) day, tracked in the catalog.

        Without a catalog there is no timestamp to consult, so every call fetches.
        """
        if symbols is None:
            m = self.store.read_membership()
            if m.empty:
                raise DataError("no symbols given and no membership stored; ingest_universe first")
            symbols = sorted(m["symbol"].unique())
        today = _now().date()
        todo = [
            s for s in symbols
            if force or self.catalog is None or not self._fetched_today(s, today)
        ]
        if not todo:
            log.info("ingest.fundamentals.skipped", symbols=len(symbols))
            return 0
        df = self.fundamentals_source.fetch_fundamentals(todo)
        n = self.store.write_fundamentals(df)
        for s in todo:
            self._record("fundamentals", s, df[df["symbol"] == s], self.fundamentals_source.name)
        log.info("ingest.fundamentals", rows=n, symbols=len(todo))
        return n

    def _fetched_today(self, symbol: str, today: date) -> bool:
        assert self.catalog is not None
        last = self.catalog.latest("fundamentals", symbol)
        return last is not None and last.ingested_at.date() == today

    # ------------------------------------------------------------------ macro
    def ingest_macro(
        self,
        start: date,
        end: date,
        series: Sequence[str] = DEFAULT_SERIES,
        full_refresh: bool = False,
    ) -> int:
        """Incremental per series (same overlap rule as prices); returns rows written."""
        stored = pd.Series(dtype="datetime64[ns]") if full_refresh else (
            self.store.max_dates("macro", "series"))
        plan = self._plan(list(series), stored, start, end, full_refresh)
        n = 0
        for frm, group in sorted(plan.items()):
            wide = self.macro_source.fetch_series(group, frm.date(), end)
            if wide.empty:
                continue
            n += self.store.write_macro(wide)
            self._record("macro", f"{frm.date()}:{end}", wide, self.macro_source.name)
        return n

    # ------------------------------------------------------------------ loads
    def load_macro(self, start: date, end: date) -> pd.DataFrame:
        return self.store.read_macro(start=start, end=end)

    def load_panel(
        self, start: date, end: date, symbols: Sequence[str] | None = None
    ) -> PanelData:
        """Build a PIT PanelData from the store (prices, membership mask, sectors, fundamentals)."""
        membership = self.store.read_membership(start, end)
        if symbols is None:
            symbols = sorted(membership["symbol"].unique()) if not membership.empty else None
        prices = self.store.read_prices(symbols, start, end)
        if prices.empty:
            raise DataError(f"no prices stored for {start}..{end}; run ingest_prices first")
        base = PanelData.from_long(prices[["date", "symbol", *_PRICE_FIELDS]])
        dates, cols = base.dates, base.symbols

        if membership.empty:
            universe = base.universe
        else:
            m = membership.assign(v=True).pivot_table(
                index="date", columns="symbol", values="v", aggfunc="last"
            )
            universe = m.reindex(index=dates, columns=cols).fillna(False).astype(bool)

        sectors = self.store.read_sectors().reindex(cols).fillna("Unknown")
        panel = PanelData(fields=base.fields, universe=universe, sectors=sectors)

        fund = self.store.read_fundamentals(list(cols))
        if not fund.empty:
            extra = align_fundamentals_pit(fund, dates, list(cols), panel.field("close"))
            panel = panel.with_fields(extra)
        return panel


def default_ingest_service() -> IngestService:
    """Wire the free sources (yfinance, EDGAR, FRED, Wikipedia S&P 500) from settings."""
    from aqp.data.sources.edgar import EdgarFundamentalsSource
    from aqp.data.sources.fred import FredMacroSource
    from aqp.data.sources.sp500 import SP500UniverseSource
    from aqp.data.sources.yfinance_source import YFinancePriceSource

    return IngestService(
        store=ParquetStore(),
        price_source=YFinancePriceSource(),
        fundamentals_source=EdgarFundamentalsSource(),
        macro_source=FredMacroSource(),
        universe_source=SP500UniverseSource(),
        catalog=Catalog(),
    )
