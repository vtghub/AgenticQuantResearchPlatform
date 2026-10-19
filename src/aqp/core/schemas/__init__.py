"""Versioned Pydantic contracts exchanged between components.

Every contract is importable from here:  ``from aqp.core.schemas import FactorSpec``.
Bump ``SCHEMA_VERSION`` on any breaking change.
"""

from aqp.core.schemas.agents import AgentRunRecord, AgentStatus
from aqp.core.schemas.backtest import (
    BacktestConfig,
    BacktestResult,
    FoldMetrics,
    PerformanceMetrics,
)
from aqp.core.schemas.base import SCHEMA_VERSION, Contract, new_id, utcnow
from aqp.core.schemas.decisions import (
    DecisionKind,
    DecisionOutcome,
    DecisionRequest,
    DecisionResult,
    PolicyAction,
)
from aqp.core.schemas.execution import (
    AccountSnapshot,
    Approval,
    BatchStatus,
    Fill,
    Order,
    OrderBatch,
    OrderStatus,
    OrderType,
    Position,
    Side,
)
from aqp.core.schemas.factor import FactorEvaluation, FactorFamily, FactorSpec, FactorStatus
from aqp.core.schemas.portfolio import OptimizerConfig, TargetPortfolio
from aqp.core.schemas.risk import LimitBreach, RiskCheckResult, RiskLimits, Severity
from aqp.core.schemas.signal import SignalSpec

__all__ = [
    "SCHEMA_VERSION",
    "AccountSnapshot",
    "AgentRunRecord",
    "AgentStatus",
    "Approval",
    "BacktestConfig",
    "BacktestResult",
    "BatchStatus",
    "Contract",
    "DecisionKind",
    "DecisionOutcome",
    "DecisionRequest",
    "DecisionResult",
    "FactorEvaluation",
    "FactorFamily",
    "FactorSpec",
    "FactorStatus",
    "Fill",
    "FoldMetrics",
    "LimitBreach",
    "OptimizerConfig",
    "Order",
    "OrderBatch",
    "OrderStatus",
    "OrderType",
    "PerformanceMetrics",
    "PolicyAction",
    "Position",
    "RiskCheckResult",
    "RiskLimits",
    "Severity",
    "Side",
    "SignalSpec",
    "TargetPortfolio",
    "new_id",
    "utcnow",
]
