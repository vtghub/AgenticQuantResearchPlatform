"""Free public market data ingestion with point-in-time correctness."""

from __future__ import annotations

from aqp.data.catalog import Catalog, DataPartition
from aqp.data.fundamentals import align_fundamentals_pit
from aqp.data.ingest import IngestService, default_ingest_service
from aqp.data.quality import (
    QualityIssue,
    QualityReport,
    jump_candidates,
    quality_gate,
    run_price_checks,
)
from aqp.data.sources.edgar import EdgarFundamentalsSource
from aqp.data.sources.fred import FredMacroSource
from aqp.data.sources.sp500 import SP500UniverseSource
from aqp.data.sources.yfinance_source import YFinancePriceSource
from aqp.data.store import ParquetStore

__all__ = [
    "Catalog",
    "DataPartition",
    "EdgarFundamentalsSource",
    "FredMacroSource",
    "IngestService",
    "ParquetStore",
    "QualityIssue",
    "QualityReport",
    "SP500UniverseSource",
    "YFinancePriceSource",
    "align_fundamentals_pit",
    "default_ingest_service",
    "jump_candidates",
    "quality_gate",
    "run_price_checks",
]
