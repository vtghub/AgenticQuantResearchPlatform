"""Helpers for orchestration integration tests (imported by the test modules).

Deterministic and offline: SQLite files in ``tmp_path``, the simulated broker, a rule-only
decision service (so no local Ollama probe happens), and ``FakeDesk``, a rule-based fake
LLM that answers each agent by inspecting its real system prompt
(``src/aqp/agents/prompts/*.md``) and returns JSON for that agent's output schema.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aqp.agents.prompts import load_prompt
from aqp.core.config import Settings
from aqp.core.db import make_engine
from aqp.core.panel import PanelData
from aqp.decisions import DecisionRegistry, DecisionService
from aqp.decisions.adapters.rule import RuleProvider
from aqp.execution import SimBroker
from aqp.llm.config import AgentConfig, LLMConfig, TierConfig, load_llm_config
from aqp.llm.fake import FunctionCompletion
from aqp.llm.router import LLMRouter
from aqp.orchestration.platform import Platform, build_platform

N_SYMBOLS = 40
N_DAYS = 500
CASH = 1_000_000.0

# Agent name -> prompt file it is driven by (the router sends the real prompt text).
PROMPT_OF_AGENT = {
    "supervisor": "supervisor",
    "research": "research",
    "critic": "critic",
    "signal": "signal",
    "risk": "risk",
}
PROMPT_TEXT = {agent: load_prompt(name, "v1") for agent, name in PROMPT_OF_AGENT.items()}

# Candidate lines in the signal prompt are FactorSummary JSON, starting with the name.
NAME_LINE = re.compile(r'^\{"name":"([a-z0-9_]+)"', re.MULTILINE)

# Strategy and factor names used across the suite.
STRATEGY = "research_blend"
THEME_REVERSAL = "Short-horizon price reversal and liquidity provision effects"
THEME_MOMENTUM = "Risk-adjusted momentum and trend quality"
GOOD_FACTOR = "-rank(pct_change(adj_close, 15))"  # passes gates, |corr| to st_reversal_5d ~0.5
REDUNDANT_FACTOR = "-rank(pct_change(adj_close, 6))"  # corr ~0.88 with st_reversal_5d
NOISE_FACTOR = "-rank(noise_field)"  # planted-alpha-free field, fails IC screen
INVALID_FACTOR = "rank(foo_field)"  # unknown field: DSL validation error


def make_settings(base: Path, *, agents_enabled: bool) -> Settings:
    base.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=base / "data",
        db_url=f"sqlite:///{(base / 'a.sqlite').as_posix()}",
        agents_enabled=agents_enabled,
    )


def build(
    base: Path, panel: PanelData, *, router: LLMRouter | None = None, agents_enabled: bool = False
) -> Platform:
    """A platform on its own SQLite file. Decisions are pinned to the rule provider so that
    the local Ollama availability probe never runs during tests."""
    settings = make_settings(base, agents_enabled=agents_enabled)
    decisions = DecisionService(
        DecisionRegistry.from_settings(settings), [RuleProvider()], None, enabled=True
    )
    return build_platform(
        settings,
        engine=make_engine(settings.db_url),
        router=router,
        decisions=decisions,
        broker=SimBroker(CASH),
        load_panel=lambda _s, _e: panel,
        panel_fields=panel.available_fields,
    )


def make_router(base: Path, desk: FakeDesk) -> LLMRouter:
    """Router with the real agent->tier map from config/llm.yaml, every tier on ollama/fake."""
    settings = make_settings(base, agents_enabled=True)
    raw = load_llm_config(settings)
    tiers = {
        name: TierConfig(models=["ollama/fake"], temperature=t.temperature, max_tokens=t.max_tokens)
        for name, t in raw.tiers.items()
    }
    agents: dict[str, AgentConfig] = dict(raw.agents)
    cfg = LLMConfig(tiers=tiers, agents=agents, cache_responses=False)
    return LLMRouter(cfg, completion_fn=FunctionCompletion(desk))


def agent_of(system: str) -> str:
    for agent, text in PROMPT_TEXT.items():
        if system.startswith(text):
            return agent
    raise AssertionError(f"unexpected system prompt: {system[:80]!r}")


def _user_text(messages: list[dict[str, str]]) -> str:
    return "\n".join(m["content"] for m in messages if m["role"] == "user")


def research_proposal(name: str, expression: str) -> dict[str, Any]:
    return {
        "name": name,
        "expression": expression,
        "family": "reversal",
        "rationale": "Liquidity provision: recent losers bounce as forced selling fades.",
    }


@dataclass
class FakeDesk:
    """Rule-based stand-in for the LLM, dispatching on the agent's system prompt.

    * supervisor -> one plan entry per theme, ``n_per_theme`` proposals each
    * research   -> ``first[theme]`` on the first attempt; once the router feeds back a
      validation failure, ``repair[theme]`` (falling back to ``first``)
    * critic     -> "reject" for expressions in ``critic_reject``, else "accept"
    * signal     -> final answer blending the candidates it is shown
    * risk       -> no concerns; recommends review only when a HARD breach is shown
    """

    themes: list[str]
    first: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    repair: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    critic_reject: set[str] = field(default_factory=set)
    n_per_theme: int = 2
    calls: Counter[str] = field(default_factory=Counter)
    critic_expressions: list[str] = field(default_factory=list)

    def __call__(self, model: str, messages: list[dict[str, str]]) -> dict[str, Any]:
        agent = agent_of(messages[0]["content"])
        self.calls[agent] += 1
        user = _user_text(messages)
        if agent == "supervisor":
            return {
                "themes": [
                    {
                        "theme": t,
                        "n_proposals": self.n_per_theme,
                        "why": "Under-explored family with no candidates yet.",
                    }
                    for t in self.themes
                ]
            }
        if agent == "research":
            found = re.search(r"Research theme: (.*)", user)
            assert found is not None, "research prompt must name its theme"
            theme = found.group(1).strip()
            repairing = any("Your answer has these problems" in m["content"] for m in messages)
            script = self.repair if repairing and theme in self.repair else self.first
            return {"proposals": [research_proposal(n, e) for n, e in script[theme]]}
        if agent == "critic":
            found = re.search(r"Factor: (\{.*\})\n", user)
            assert found is not None, "critic prompt must carry the factor"
            expression = json.loads(found.group(1))["expression"]
            self.critic_expressions.append(expression)
            if expression in self.critic_reject:
                return {
                    "verdict": "reject",
                    "confidence": 0.8,
                    "issues": [
                        {
                            "category": "data_snooping",
                            "severity": "high",
                            "detail": "Evidence is not robust at this horizon.",
                        }
                    ],
                }
            return {"verdict": "accept", "confidence": 0.7, "issues": []}
        if agent == "signal":
            names = list(dict.fromkeys(NAME_LINE.findall(user)))[:5]
            return {
                "action": "final",
                "final": {
                    "name": STRATEGY,
                    "factors": names,
                    "weighting": "equal",
                    "neutralize": ["sector"],
                    "rationale": "Equal weight across low-correlation candidates.",
                },
            }
        if agent == "risk":
            hard = '"severity":"hard"' in user
            return {
                "summary": "Within configured limits.",
                "concerns": [],
                "recommend_human_review": hard,
            }
        raise AssertionError(f"no scripted reply for agent {agent!r}")
