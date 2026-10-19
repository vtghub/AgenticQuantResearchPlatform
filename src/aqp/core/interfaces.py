"""Protocols at component boundaries. Implementations live in their own packages;
consumers depend only on these, so any adapter can be swapped by config.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from typing import Protocol, TypeVar, runtime_checkable

import pandas as pd
from pydantic import BaseModel

from aqp.core.panel import PanelData
from aqp.core.schemas import (
    AccountSnapshot,
    DecisionRequest,
    DecisionResult,
    Fill,
    Order,
)

T = TypeVar("T", bound=BaseModel)

# ------------------------------------------------------------ construction
WeightFn = Callable[[pd.Timestamp, pd.Series, pd.Series, PanelData], pd.Series]
"""Portfolio construction hook used by the backtest engine (and live rebalance).

Args: (as_of, alpha cross-section on as_of [index=symbols in universe],
previous weights [index=symbols, may be empty], panel sliced to <= as_of).
Returns target weights (fraction of NAV, signed) indexed by symbol. Must not
look at data after ``as_of``.
"""

# --------------------------------------------------------------------- data
PRICE_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "adj_close", "volume"]
FUNDAMENTAL_COLUMNS = ["symbol", "concept", "period_end", "filed", "value", "form", "fiscal_period"]


@runtime_checkable
class PriceSource(Protocol):
    name: str

    def fetch_prices(self, symbols: Sequence[str], start: date, end: date) -> pd.DataFrame:
        """Long frame with exactly PRICE_COLUMNS; date is tz-naive; may omit missing symbols."""
        ...


@runtime_checkable
class FundamentalsSource(Protocol):
    name: str

    def fetch_fundamentals(self, symbols: Sequence[str]) -> pd.DataFrame:
        """Long frame with FUNDAMENTAL_COLUMNS. ``filed`` is the PIT availability date."""
        ...


@runtime_checkable
class MacroSource(Protocol):
    name: str

    def fetch_series(self, series_ids: Sequence[str], start: date, end: date) -> pd.DataFrame:
        """Wide frame: index=date (observation date, PIT-lagged by the source), cols=series ids."""
        ...


@runtime_checkable
class UniverseSource(Protocol):
    name: str

    def membership(self, start: date, end: date) -> pd.DataFrame:
        """Long frame [date, symbol] of index members per date (or [symbol, start, end] intervals
        converted by the source to daily membership)."""
        ...

    def sectors(self) -> pd.Series:
        """symbol -> sector."""
        ...


# ---------------------------------------------------------------- execution
@runtime_checkable
class Broker(Protocol):
    name: str

    def submit(self, order: Order) -> str:
        """Submit; returns broker order id. Must be idempotent on ``order.id``."""
        ...

    def cancel(self, broker_order_id: str) -> None: ...

    def poll_fills(self) -> list[Fill]:
        """Fills since the last poll."""
        ...

    def account(self) -> AccountSnapshot: ...


# ---------------------------------------------------------------- decisions
@runtime_checkable
class DecisionProvider(Protocol):
    name: str

    def available(self) -> bool:
        """Cheap health check (credentials present, endpoint reachable)."""
        ...

    def decide(self, request: DecisionRequest) -> DecisionResult: ...


# ---------------------------------------------------------------------- llm
@runtime_checkable
class StructuredLLM(Protocol):
    """Minimal LLM surface used by agents: messages in, validated model out."""

    def complete(
        self,
        *,
        tier: str,
        system: str,
        messages: list[dict[str, str]],
        output_type: type[T],
        agent: str,
    ) -> T: ...
