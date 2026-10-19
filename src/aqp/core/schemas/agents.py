from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import Field

from aqp.core.schemas.base import Contract, new_id, utcnow


class AgentStatus(StrEnum):
    OK = "ok"
    INVALID_OUTPUT = "invalid_output"
    BUDGET_EXCEEDED = "budget_exceeded"
    ERROR = "error"
    DISABLED = "disabled"


class AgentRunRecord(Contract):
    """Audit record for one agent invocation (stored + exported to tracing)."""

    id: str = Field(default_factory=lambda: new_id("run"))
    agent: str
    model: str
    prompt_version: str
    status: AgentStatus
    steps: int = 0
    tool_calls: list[str] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    output: dict[str, Any] | None = None
    error: str | None = None
    started_at: datetime = Field(default_factory=utcnow)
