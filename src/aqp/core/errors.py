"""Exception hierarchy. Catch specific subclasses; never bare ``Exception``."""


class AQPError(Exception):
    """Base class for all platform errors."""


class ConfigError(AQPError):
    pass


class DataError(AQPError):
    """Missing, malformed or failed-quality-check data."""


class DataSourceError(DataError):
    """Upstream source (yfinance/EDGAR/FRED) failed or returned nothing."""


class LookAheadError(DataError):
    """An operation would use information not available at the decision time."""


class DSLError(AQPError):
    """Invalid factor expression (syntax, unknown op/field, bad arity)."""


class BacktestError(AQPError):
    pass


class HoldoutLockedError(BacktestError):
    """Attempt to evaluate on the holdout window without an approved promotion."""


class OptimizationError(AQPError):
    """Optimizer infeasible / solver failure."""


class RiskLimitBreach(AQPError):
    """Hard risk limit violated; the action must not proceed."""


class ExecutionError(AQPError):
    pass


class ApprovalRequired(ExecutionError):
    """Order batch needs human approval before submission."""


class BrokerError(ExecutionError):
    pass


class LLMError(AQPError):
    """LLM call failed after retries/fallbacks, or produced invalid output."""


class BudgetExceeded(LLMError):
    pass


class DecisionError(AQPError):
    pass
