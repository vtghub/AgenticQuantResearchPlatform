"""Offline end-to-end demo on the synthetic market (no network, LLM optional).

research cycle -> DRAFT strategy -> human activation -> rebalance -> PENDING batch
-> human approval -> sim broker fills at next open -> reconcile.
The 'human' steps are explicit arguments so the demo never self-approves silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from aqp.core.config import Settings
from aqp.core.db import make_engine
from aqp.core.panel import PanelData
from aqp.decisions import DecisionRegistry, DecisionService, DecisionStore, RuleProvider
from aqp.execution import SimBroker
from aqp.llm.router import LLMRouter
from aqp.orchestration.platform import build_platform
from aqp.orchestration.rebalance import RebalancePipeline
from aqp.orchestration.research import ResearchCycle
from aqp.testing.synthetic import SyntheticSpec, make_panel


@dataclass
class DemoResult:
    research: dict[str, Any]
    rebalance: dict[str, Any] | None = None
    fills: int = 0
    positions: int = 0
    steps: list[str] = field(default_factory=list)


def run_demo(workdir: Path, *, approver: str | None = "human:demo",
             router: LLMRouter | bool | None = None, n_symbols: int = 60,
             n_days: int = 756) -> DemoResult:
    workdir.mkdir(parents=True, exist_ok=True)
    db_url = f"sqlite:///{(workdir / 'aqp.sqlite').as_posix()}"
    settings = Settings(data_dir=workdir / "data", db_url=db_url,
                        agents_enabled=router not in (None, False))
    panel: PanelData = make_panel(SyntheticSpec(n_symbols=n_symbols, n_days=n_days))
    broker = SimBroker(initial_cash=settings.sim_initial_cash)
    engine = make_engine(settings.db_url)
    decisions = None
    if router in (None, False):  # fully deterministic demo: rule-based decisions only
        decisions = DecisionService(DecisionRegistry.from_settings(settings), [RuleProvider()],
                                    DecisionStore(engine), enabled=True)
    platform = build_platform(settings, engine=engine, router=router, decisions=decisions,
                              broker=broker, load_panel=lambda _s, _e: panel,
                              panel_fields=panel.available_fields)
    rr = ResearchCycle(platform).run(panel, n_proposals=2, max_themes=1,
                                     strategy_name="demo_blend")
    result = DemoResult(research=rr.to_dict())
    result.steps.append(f"research: {len(rr.candidates)} candidates, "
                        f"strategy_saved={rr.strategy_saved}")
    if not rr.strategy_saved or approver is None:
        return result
    platform.strategies.activate("demo_blend", approver)
    result.steps.append(f"strategy activated by {approver}")

    as_of = panel.dates[-2]  # leave one day to fill at the next open
    rb = RebalancePipeline(platform).run("demo_blend", as_of=as_of.date(), panel=panel)
    result.rebalance = rb.to_dict()
    batch = rb.batch
    assert batch is not None
    result.steps.append(f"batch {batch.id}: {batch.status.value}, {len(batch.orders)} orders, "
                        f"escalations={len(batch.escalation_reasons)}")
    if batch.status.value != "pending_approval":
        return result
    platform.oms.approve(batch.id, approver, comment="demo approval")
    platform.oms.submit(batch.id)
    nxt = panel.dates[-1]
    opens = pd.Series(panel.field("open").loc[nxt], dtype=float).dropna()
    broker.set_market(nxt.date(), {str(k): float(v) for k, v in opens.items()})
    fills = platform.oms.reconcile()
    result.fills = len(fills)
    result.positions = len(broker.account().positions)
    result.steps.append(f"approved, submitted, {len(fills)} fills on {nxt.date()}")
    return result
