"""Ingestion orchestration and panel loading."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import pandas as pd

from aqp.core.errors import DataError
from aqp.core.interfaces import (
    FundamentalsSource,
    MacroSource,
    PriceSource,
    UniverseSource,
)
from aqp.core.logging import get_logger
from aqp.core.panel import PanelData
from aqp.data.catalog import Catalog, frame_checksum
from aqp.data.fundamentals import align_fundamentals_pit
from aqp.data.quality import QualityReport, run_price_checks
from aqp.data.sources.fred import DEFAULT_SERIES
from aqp.data.store import ParquetStore

log = get_logger(__name__)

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

    # ----------------------------------------------------------------- prices
    def ingest_prices(
        self, start: date, end: date, symbols: Sequence[str] | None = None
    ) -> QualityReport:
        syms = list(symbols) if symbols is not None else self._universe_symbols(start, end)
        df = self.price_source.fetch_prices(syms, start, end)
        report = run_price_checks(df)
        for issue in report.issues[:50]:
            log.warning("quality.issue", **issue.model_dump())
        log.info("ingest.prices", rows=len(df), passed=report.passed, summary=report.summary)
        self.store.write_prices(df)
        years = pd.to_datetime(df["date"]).dt.year
        for year, chunk in df.groupby(years):
            self._record("prices", str(year), chunk, self.price_source.name)
        return report

    # ----------------------------------------------------------- fundamentals
    def ingest_fundamentals(self, symbols: Sequence[str] | None = None) -> int:
        if symbols is None:
            m = self.store.read_membership()
            if m.empty:
                raise DataError("no symbols given and no membership stored; ingest_universe first")
            symbols = sorted(m["symbol"].unique())
        df = self.fundamentals_source.fetch_fundamentals(list(symbols))
        n = self.store.write_fundamentals(df)
        self._record("fundamentals", "all", df, self.fundamentals_source.name)
        log.info("ingest.fundamentals", rows=n)
        return n

    # ------------------------------------------------------------------ macro
    def ingest_macro(
        self, start: date, end: date, series: Sequence[str] = DEFAULT_SERIES
    ) -> int:
        wide = self.macro_source.fetch_series(list(series), start, end)
        n = self.store.write_macro(wide)
        self._record("macro", f"{start}:{end}", wide, self.macro_source.name)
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
