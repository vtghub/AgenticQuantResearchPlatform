"""AgentRunStore sqlite roundtrip and prompt loading for every agent."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import aqp.agents.store as store_module
from aqp.agents.agents import (
    CriticAgent,
    DataTriageAgent,
    ReportingAgent,
    ResearchAgent,
    RiskAgent,
    SignalAgent,
    SupervisorAgent,
)
from aqp.agents.prompts import PROMPT_DIR, load_prompt
from aqp.agents.store import AgentRunStore
from aqp.core.db import Base, make_engine
from aqp.core.errors import ConfigError
from aqp.core.schemas import AgentRunRecord, AgentStatus

AGENT_CLASSES = [
    ResearchAgent,
    CriticAgent,
    SignalAgent,
    RiskAgent,
    ReportingAgent,
    DataTriageAgent,
    SupervisorAgent,
]


# ----------------------------------------------------------------------- store
@pytest.fixture()
def store(tmp_path: Path) -> AgentRunStore:
    engine = make_engine("sqlite:///" + (tmp_path / "agents.db").as_posix())
    Base.metadata.create_all(engine)
    assert store_module.AgentRunRow.__tablename__ == "agent_runs"
    return AgentRunStore(engine)


def make_record(agent: str, started: datetime, status: AgentStatus = AgentStatus.OK,
                ) -> AgentRunRecord:
    return AgentRunRecord(
        agent=agent,
        model="ollama/test-a",
        prompt_version=f"{agent}.v1",
        status=status,
        steps=2,
        input_tokens=11,
        output_tokens=7,
        cost_usd=0.0,
        latency_ms=12.5,
        tool_calls=["factor_stats"],
        output={"proposals": [{"name": "mom_20"}]},
        started_at=started,
    )


def test_roundtrip_preserves_the_full_record(store: AgentRunStore) -> None:
    rec = make_record("research", datetime(2026, 1, 2, 9, 30, tzinfo=UTC))
    store.record(rec)
    [loaded] = store.recent()
    assert loaded == rec


def test_record_is_an_upsert_on_id(store: AgentRunStore) -> None:
    rec = make_record("research", datetime(2026, 1, 2, tzinfo=UTC))
    store.record(rec)
    rec.status = AgentStatus.ERROR
    rec.error = "later failure"
    store.record(rec)
    rows = store.recent()
    assert len(rows) == 1
    assert rows[0].status == AgentStatus.ERROR
    assert rows[0].error == "later failure"


def test_recent_filters_by_agent_and_orders_newest_first(store: AgentRunStore) -> None:
    base = datetime(2026, 1, 2, tzinfo=UTC)
    older = make_record("research", base)
    newer = make_record("research", base + timedelta(hours=1))
    other = make_record("risk", base + timedelta(hours=2))
    for rec in (older, newer, other):
        store.record(rec)

    research = store.recent(agent="research")
    assert [r.id for r in research] == [newer.id, older.id]
    assert [r.id for r in store.recent()] == [other.id, newer.id, older.id]


def test_recent_respects_limit(store: AgentRunStore) -> None:
    base = datetime(2026, 1, 2, tzinfo=UTC)
    for i in range(5):
        store.record(make_record("research", base + timedelta(minutes=i)))
    assert len(store.recent(limit=2)) == 2


def test_recent_on_empty_store_returns_empty_list(store: AgentRunStore) -> None:
    assert store.recent() == []


# --------------------------------------------------------------------- prompts
@pytest.mark.parametrize("agent_cls", AGENT_CLASSES, ids=lambda c: c.__name__)
def test_every_agent_prompt_loads(agent_cls: type) -> None:
    text = load_prompt(agent_cls.prompt_name, agent_cls.prompt_version)
    assert isinstance(text, str)
    assert len(text) > 50


def test_every_prompt_file_belongs_to_an_agent() -> None:
    referenced = {f"{c.prompt_name}.{c.prompt_version}" for c in AGENT_CLASSES}
    on_disk = {p.name.removesuffix(".md") for p in PROMPT_DIR.glob("*.md")}
    assert on_disk == referenced


def test_missing_prompt_raises_config_error() -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_prompt("does_not_exist", "v9")
