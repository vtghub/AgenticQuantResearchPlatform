from __future__ import annotations

from aqp.llm.config import AgentConfig

# Every production agent must be configured explicitly (unknown agents raise ConfigError).
DEFAULT_AGENTS: dict[str, AgentConfig] = {
    name: AgentConfig(tier=tier)
    for name, tier in {
        "research": "reasoning", "critic": "reasoning", "signal": "coding", "risk": "reasoning",
        "reporting": "light", "data_triage": "light", "supervisor": "reasoning",
        "dummy": "light", "echo": "light", "tooly": "coding", "test": "light",
    }.items()
}


def with_defaults(agents: dict[str, AgentConfig] | None) -> dict[str, AgentConfig]:
    return {**DEFAULT_AGENTS, **(agents or {})}
