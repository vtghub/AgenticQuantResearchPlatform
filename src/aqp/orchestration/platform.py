"""Composition root: builds every component once and wires dependencies explicitly.

Everything is injectable (router, decision service, broker, panel loader), so the
same flows run in production, in CI with fakes, and in the offline demo.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

from sqlalchemy import Engine

from aqp.agents import (
    CriticAgent,
    DataTriageAgent,
    ReportingAgent,
    ResearchAgent,
    RiskAgent,
    SignalAgent,
    SupervisorAgent,
)
from aqp.agents.store import AgentRunStore
from aqp.backtest.runner import BacktestRunner
from aqp.backtest.trial_registry import TrialRegistry
from aqp.core.config import Settings, get_settings
from aqp.core.db import get_engine, init_db
from aqp.core.errors import DSLError
from aqp.core.interfaces import Broker
from aqp.core.logging import get_logger
from aqp.core.panel import PanelData
from aqp.decisions import DecisionService, default_decision_service
from aqp.execution import ExecutionStore, OrderManager, make_broker
from aqp.factors import FactorRegistry
from aqp.features import validate
from aqp.llm.router import LLMRouter
from aqp.orchestration.strategies import StrategyStore

log = get_logger(__name__)

PanelLoader = Callable[[date, date], PanelData]


@dataclass
class Platform:
    settings: Settings
    engine: Engine
    factor_registry: FactorRegistry
    trials: TrialRegistry
    backtests: BacktestRunner
    decisions: DecisionService
    strategies: StrategyStore
    oms: OrderManager
    broker: Broker
    router: LLMRouter | None
    agent_runs: AgentRunStore
    load_panel: PanelLoader
    agents: dict[str, object] = field(default_factory=dict)

    # agent accessors (typed)
    @property
    def research_agent(self) -> ResearchAgent:
        return self.agents["research"]  # type: ignore[return-value]

    @property
    def critic_agent(self) -> CriticAgent:
        return self.agents["critic"]  # type: ignore[return-value]

    @property
    def signal_agent(self) -> SignalAgent:
        return self.agents["signal"]  # type: ignore[return-value]

    @property
    def risk_agent(self) -> RiskAgent:
        return self.agents["risk"]  # type: ignore[return-value]

    @property
    def supervisor_agent(self) -> SupervisorAgent:
        return self.agents["supervisor"]  # type: ignore[return-value]

    @property
    def reporting_agent(self) -> ReportingAgent:
        return self.agents["reporting"]  # type: ignore[return-value]

    @property
    def triage_agent(self) -> DataTriageAgent:
        return self.agents["data_triage"]  # type: ignore[return-value]


def make_expression_validator(fields: list[str]) -> Callable[[str], str | None]:
    def _check(expr: str) -> str | None:
        try:
            validate(expr, fields)
        except DSLError as exc:
            return str(exc)
        return None

    return _check


def _default_router(settings: Settings) -> LLMRouter | None:
    if not settings.agents_enabled:
        return None
    try:
        from aqp.llm.router import default_router

        return default_router()
    except Exception as exc:  # missing config/extra -> run without agents, loudly
        log.warning("agents.disabled", reason=str(exc))
        return None


def _default_panel_loader() -> PanelLoader:
    from aqp.data import default_ingest_service

    svc = default_ingest_service()
    return svc.load_panel


def build_platform(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
    router: LLMRouter | bool | None = True,
    decisions: DecisionService | None = None,
    broker: Broker | None = None,
    load_panel: PanelLoader | None = None,
    panel_fields: list[str] | None = None,
) -> Platform:
    """Wire all components.

    ``router=True`` builds the LLM router from config (None if agents are disabled);
    ``None``/``False`` runs without any LLM; an ``LLMRouter`` instance is used as given.
    """
    settings = settings or get_settings()
    engine = engine or get_engine(settings.db_url)
    init_db(engine)
    llm = _default_router(settings) if router is True else (router or None)
    agent_runs = AgentRunStore(engine)
    trials = TrialRegistry(engine)
    broker = broker or make_broker(settings, engine)
    platform = Platform(
        settings=settings,
        engine=engine,
        factor_registry=FactorRegistry(engine),
        trials=trials,
        backtests=BacktestRunner(trials),
        decisions=decisions or default_decision_service(settings, engine),
        strategies=StrategyStore(engine),
        oms=OrderManager(broker, ExecutionStore(engine),
                         require_approval=settings.require_order_approval),
        broker=broker,
        router=llm,
        agent_runs=agent_runs,
        load_panel=load_panel or _default_panel_loader(),
    )
    rec = agent_runs.record
    validator = make_expression_validator(panel_fields or [])
    enabled = settings.agents_enabled and llm is not None
    platform.agents = {
        "research": ResearchAgent(llm, validator, enabled=enabled, recorder=rec),
        "critic": CriticAgent(llm, validator, enabled=enabled, recorder=rec),
        "signal": SignalAgent(llm, [], enabled=enabled, recorder=rec),
        "risk": RiskAgent(llm, enabled=enabled, recorder=rec),
        "reporting": ReportingAgent(llm, enabled=enabled, recorder=rec),
        "data_triage": DataTriageAgent(llm, enabled=enabled, recorder=rec),
        "supervisor": SupervisorAgent(llm, enabled=enabled, recorder=rec),
    }
    return platform


def bind_panel_fields(platform: Platform, panel: PanelData) -> None:
    """Point the DSL validators of research/critic agents at this panel's fields."""
    validator = make_expression_validator(panel.available_fields)
    platform.research_agent.validate_expression = validator
    platform.critic_agent.validate_expression = validator
