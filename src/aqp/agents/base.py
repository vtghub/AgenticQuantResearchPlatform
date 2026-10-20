"""Agent framework: bounded, typed, auditable LLM agents over deterministic tools.

Design rules (enforced here, not left to prompts):

1. **Typed I/O.** An agent maps a Pydantic input to a Pydantic output. The LLM
   only ever produces JSON that is validated against the output model.
2. **Domain validation loop.** After schema validation, ``check()`` runs
   deterministic domain checks (e.g. "does this factor expression parse?").
   Failures are fed back verbatim for another attempt, bounded by ``max_steps``.
3. **Tools are deterministic code.** In tool mode the model may only *request*
   a registered tool with schema-validated arguments; the runner executes it and
   returns the observation. Tools never place orders or alter limits.
4. **Bounded.** Step limits, per-call retries, budgets and an explicit DISABLED
   mode (``AQP_AGENTS_ENABLED=false``) so the platform runs without any LLM.
5. **Audited.** Every run yields an ``AgentRunRecord`` (model, prompt version,
   tokens, cost, tool calls, output) that is persisted.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Generic, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError, create_model

from aqp.agents.prompts import load_prompt
from aqp.core.errors import BudgetExceeded, LLMError
from aqp.core.logging import get_logger
from aqp.core.schemas import AgentRunRecord, AgentStatus
from aqp.llm.config import LLMConfig
from aqp.llm.router import CallMeta, LLMRouter, Message

log = get_logger(__name__)

In = TypeVar("In", bound=BaseModel)
Out = TypeVar("Out", bound=BaseModel)


# ----------------------------------------------------------------- tools
@dataclass(frozen=True)
class Tool:
    """A deterministic function exposed to an agent."""

    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[Any], Any]  # receives a validated args_model instance

    def run(self, raw_args: dict[str, Any]) -> str:
        try:
            args = self.args_model.model_validate(raw_args)
        except ValidationError as exc:
            return f"ERROR: invalid arguments for {self.name}: {exc}"[:2000]
        try:
            result = self.fn(args)
        except Exception as exc:  # observation for the model, not a crash
            return f"ERROR: {self.name} failed: {type(exc).__name__}: {exc}"[:2000]
        if isinstance(result, BaseModel):
            return result.model_dump_json()
        if isinstance(result, str):
            return result
        return json.dumps(result, default=str)

    def signature(self) -> str:
        schema = self.args_model.model_json_schema()
        return f"- {self.name}: {self.description}\n  args schema: {json.dumps(schema)}"


# ---------------------------------------------------------------- results
@dataclass
class AgentResult(Generic[Out]):
    output: Out | None
    record: AgentRunRecord
    feedback: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.output is not None and self.record.status == AgentStatus.OK


RunRecorder = Callable[[AgentRunRecord], None]


# ------------------------------------------------------------------ agent
class Agent(ABC, Generic[In, Out]):
    """Single-shot agent with a domain-validation repair loop."""

    name: ClassVar[str]
    prompt_name: ClassVar[str]
    prompt_version: ClassVar[str] = "v1"
    output_type: ClassVar[type[BaseModel]]

    def __init__(self, router: LLMRouter | None, *, enabled: bool = True,
                 recorder: RunRecorder | None = None) -> None:
        self.router = router
        self.enabled = enabled and router is not None
        self.recorder = recorder

    # -- to implement -----------------------------------------------------
    @abstractmethod
    def render(self, inp: In) -> str:
        """User message content for the task (facts, constraints, context)."""

    def check(self, out: Out, inp: In) -> list[str]:
        """Deterministic domain checks; return human-readable problems (empty = OK)."""
        return []

    # -- machinery --------------------------------------------------------
    @property
    def config(self) -> LLMConfig:
        assert self.router is not None
        return self.router.config

    def system_prompt(self) -> str:
        return load_prompt(self.prompt_name, self.prompt_version)

    def _new_record(self, model: str = "") -> AgentRunRecord:
        return AgentRunRecord(agent=self.name, model=model,
                              prompt_version=f"{self.prompt_name}.{self.prompt_version}",
                              status=AgentStatus.OK)

    def _finish(self, rec: AgentRunRecord, t0: float, out: BaseModel | None) -> None:
        rec.latency_ms = (time.perf_counter() - t0) * 1000
        rec.output = out.model_dump(mode="json") if out is not None else None
        if self.recorder:
            try:
                self.recorder(rec)
            except Exception as exc:  # auditing must not break research
                log.error("agent.record_failed", agent=self.name, error=str(exc))

    @staticmethod
    def _accumulate(rec: AgentRunRecord, meta: CallMeta) -> None:
        rec.model = meta.model or rec.model
        rec.input_tokens += meta.input_tokens
        rec.output_tokens += meta.output_tokens
        rec.cost_usd += meta.cost_usd

    def run(self, inp: In) -> AgentResult[Out]:
        t0 = time.perf_counter()
        rec = self._new_record()
        if not self.enabled or self.router is None:
            rec.status = AgentStatus.DISABLED
            self._finish(rec, t0, None)
            return AgentResult(None, rec)
        cfg = self.config.agent(self.name)
        messages: list[Message] = [{"role": "user", "content": self.render(inp)}]
        feedback: list[str] = []
        out: Out | None = None
        for step in range(cfg.max_steps):
            rec.steps = step + 1
            try:
                candidate, meta = self.router.complete_with_meta(
                    tier=cfg.tier, system=self.system_prompt(), messages=messages,
                    output_type=self.output_type, agent=self.name,
                )
            except BudgetExceeded as exc:
                rec.status, rec.error = AgentStatus.BUDGET_EXCEEDED, str(exc)
                break
            except LLMError as exc:
                rec.status, rec.error = AgentStatus.ERROR, str(exc)[:2000]
                break
            self._accumulate(rec, meta)
            typed: Out = candidate  # type: ignore[assignment]
            problems = self.check(typed, inp)
            if not problems:
                out = typed
                rec.status = AgentStatus.OK
                break
            feedback.extend(problems)
            rec.status = AgentStatus.INVALID_OUTPUT
            messages = [
                *messages,
                {"role": "assistant", "content": typed.model_dump_json()},
                {"role": "user", "content": "Your answer has these problems; fix all of them "
                                            "and answer again:\n- " + "\n- ".join(problems)},
            ]
        self._finish(rec, t0, out)
        return AgentResult(out, rec, feedback)


class ToolAgent(Agent[In, Out]):
    """ReAct-style agent for capable models: each step is either a tool call or a final answer.

    The step schema is generated per agent: ``{thought, action: "tool"|"final",
    tool, args, final: <Out>|null}``. Observations are appended as user messages.
    """

    tools: ClassVar[list[str]] = []

    def __init__(self, router: LLMRouter | None, tools: list[Tool], *, enabled: bool = True,
                 recorder: RunRecorder | None = None) -> None:
        super().__init__(router, enabled=enabled, recorder=recorder)
        self._tools = {t.name: t for t in tools}

    def set_tools(self, tools: list[Tool]) -> None:
        """Replace the tool set (tools are usually bound to per-run data)."""
        self._tools = {t.name: t for t in tools}

    def _step_model(self) -> type[BaseModel]:
        # ``tool`` is a free string (not a Literal of registered names) on purpose: a
        # hallucinated tool name should come back as an ERROR observation the model can
        # learn from, rather than burning schema-repair retries in the router.
        fields: dict[str, Any] = {
            "thought": (str, Field(default="", max_length=1000)),
            "action": (Literal["tool", "final"], ...),
            "tool": (str | None, Field(default=None, description=f"one of {list(self._tools)}")),
            "args": (dict[str, Any], Field(default_factory=dict)),
            "final": (self.output_type | None, None),
        }
        model: type[BaseModel] = create_model(f"{self.name.title()}Step", **fields)
        return model

    def system_prompt(self) -> str:
        tool_doc = "\n".join(t.signature() for t in self._tools.values())
        return (f"{super().system_prompt()}\n\n## Tools\nCall at most one tool per step by "
                f"answering with action='tool'. When done, answer with action='final' and "
                f"put the result in 'final'.\n{tool_doc}")

    def run(self, inp: In) -> AgentResult[Out]:
        t0 = time.perf_counter()
        rec = self._new_record()
        if not self.enabled or self.router is None:
            rec.status = AgentStatus.DISABLED
            self._finish(rec, t0, None)
            return AgentResult(None, rec)
        cfg = self.config.agent(self.name)
        step_model = self._step_model()
        messages: list[Message] = [{"role": "user", "content": self.render(inp)}]
        feedback: list[str] = []
        out: Out | None = None
        rec.status = AgentStatus.ERROR
        for step in range(cfg.max_steps):
            rec.steps = step + 1
            try:
                st, meta = self.router.complete_with_meta(
                    tier=cfg.tier, system=self.system_prompt(), messages=messages,
                    output_type=step_model, agent=self.name,
                )
            except BudgetExceeded as exc:
                rec.status, rec.error = AgentStatus.BUDGET_EXCEEDED, str(exc)
                break
            except LLMError as exc:
                rec.status, rec.error = AgentStatus.ERROR, str(exc)[:2000]
                break
            self._accumulate(rec, meta)
            data: dict[str, Any] = st.model_dump()
            messages.append({"role": "assistant", "content": st.model_dump_json()})
            if data["action"] == "tool":
                tool = self._tools.get(str(data.get("tool")))
                if tool is None:
                    obs = (f"ERROR: unknown tool {data.get('tool')!r}; "
                           f"available: {list(self._tools)}")
                else:
                    rec.tool_calls.append(tool.name)
                    obs = tool.run(data.get("args") or {})
                messages.append({"role": "user", "content": f"Observation:\n{obs[:6000]}"})
                continue
            final_raw = data.get("final")
            if final_raw is None:
                messages.append({"role": "user", "content": "action='final' requires 'final'."})
                continue
            typed: Out = self.output_type.model_validate(final_raw)  # type: ignore[assignment]
            problems = self.check(typed, inp)
            if problems:
                feedback.extend(problems)
                rec.status = AgentStatus.INVALID_OUTPUT
                messages.append({"role": "user", "content": "Problems with your final answer; "
                                 "fix them:\n- " + "\n- ".join(problems)})
                continue
            out, rec.status = typed, AgentStatus.OK
            break
        else:
            if out is None and rec.status in (AgentStatus.ERROR, AgentStatus.INVALID_OUTPUT):
                rec.error = "step limit reached without an accepted final answer"
        self._finish(rec, t0, out)
        return AgentResult(out, rec, feedback)
