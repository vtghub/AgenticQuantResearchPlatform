from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import Field

from aqp.core.schemas.base import Contract, new_id, utcnow
from aqp.core.schemas.risk import RiskCheckResult


class Side(StrEnum):
    BUY = "buy"
    SELL = "sell"


class OrderType(StrEnum):
    MARKET = "market"
    LIMIT = "limit"
    MOO = "moo"  # market-on-open (default for daily rebalances)


class OrderStatus(StrEnum):
    NEW = "new"
    SUBMITTED = "submitted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"  # e.g. unfilled opening-auction order
    REJECTED = "rejected"


class BatchStatus(StrEnum):
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    SUBMITTED = "submitted"
    COMPLETED = "completed"
    FAILED = "failed"


class Order(Contract):
    id: str = Field(default_factory=lambda: new_id("ord"))
    batch_id: str | None = None
    symbol: str
    side: Side
    quantity: int = Field(gt=0)
    order_type: OrderType = OrderType.MOO
    limit_price: float | None = None
    reference_price: float  # price used to size the order
    status: OrderStatus = OrderStatus.NEW
    broker_order_id: str | None = None
    filled_quantity: int = 0
    avg_fill_price: float | None = None
    created_at: datetime = Field(default_factory=utcnow)

    @property
    def notional(self) -> float:
        return self.quantity * self.reference_price


class Approval(Contract):
    approver: str  # "human:<id>"; agents/decisions may never approve
    approved: bool
    comment: str = ""
    at: datetime = Field(default_factory=utcnow)


class OrderBatch(Contract):
    id: str = Field(default_factory=lambda: new_id("batch"))
    strategy: str
    as_of: date
    target_portfolio_id: str
    orders: list[Order]
    status: BatchStatus = BatchStatus.PENDING_APPROVAL
    pretrade: RiskCheckResult
    approvals: list[Approval] = Field(default_factory=list)
    escalation_reasons: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)

    @property
    def gross_notional(self) -> float:
        return float(sum(o.notional for o in self.orders))


class Fill(Contract):
    id: str = Field(default_factory=lambda: new_id("fill"))
    order_id: str
    symbol: str
    side: Side
    quantity: int = Field(gt=0)
    price: float = Field(gt=0)
    fees: float = 0.0
    at: datetime = Field(default_factory=utcnow)


class Position(Contract):
    symbol: str
    quantity: int  # signed
    avg_cost: float
    market_price: float | None = None

    @property
    def market_value(self) -> float:
        px = self.market_price if self.market_price is not None else self.avg_cost
        return self.quantity * px


class AccountSnapshot(Contract):
    as_of: datetime = Field(default_factory=utcnow)
    cash: float
    equity: float  # NAV
    positions: dict[str, Position] = Field(default_factory=dict)
    broker: str = "sim"
    trading_date: date | None = None
