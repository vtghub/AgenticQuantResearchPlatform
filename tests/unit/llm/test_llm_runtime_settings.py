"""Timeout/context settings reach the transport; unconfigured hosted providers are skipped."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from aqp.core.errors import LLMError
from aqp.llm.config import AgentConfig, LLMConfig, TierConfig, has_credentials, load_llm_config
from aqp.llm.fake import ScriptedCompletion
from aqp.llm.ratelimit import RateLimiter
from aqp.llm.router import BudgetTracker, LLMRouter


class Out(BaseModel):
    ok: bool


def _router(models: list[str], scripted: ScriptedCompletion, *, check: bool,
            **cfg: float) -> LLMRouter:
    config = LLMConfig(
        tiers={"light": TierConfig(models=models)},
        agents={"a": AgentConfig(tier="light", max_retries=0)},
        cache_responses=False, **cfg,
    )
    return LLMRouter(config, completion_fn=scripted, limiter=RateLimiter({}),
                     budget=BudgetTracker(0.0), check_credentials=check)


def test_timeout_and_context_are_forwarded() -> None:
    scripted = ScriptedCompletion([{"ok": True}])
    r = _router(["ollama/m"], scripted, check=False, request_timeout_s=900, ollama_num_ctx=16384)
    r.complete(tier="light", system="s", messages=[{"role": "user", "content": "x"}],
               output_type=Out, agent="a")
    call = scripted.calls[0]
    assert call["timeout_s"] == 900 and call["num_ctx"] == 16384


def test_repo_config_has_generous_defaults() -> None:
    cfg = load_llm_config()
    assert cfg.request_timeout_s >= 300 and cfg.ollama_num_ctx >= 8192


def test_provider_without_key_is_skipped_not_called(monkeypatch: pytest.MonkeyPatch) -> None:
    for env in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    scripted = ScriptedCompletion([{"ok": True}])
    r = _router(["gemini/g", "groq/l", "ollama/m"], scripted, check=True)
    out = r.complete(tier="light", system="s", messages=[{"role": "user", "content": "x"}],
                     output_type=Out, agent="a")
    assert out.ok
    assert [c["model"] for c in scripted.calls] == ["ollama/m"]  # hosted providers never hit


def test_key_in_environment_enables_the_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert has_credentials("gemini/gemini-2.0-flash") and has_credentials("ollama/m")
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert not has_credentials("gemini/gemini-2.0-flash")


def test_all_models_skipped_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    r = _router(["groq/l"], ScriptedCompletion([]), check=True)
    with pytest.raises(LLMError, match="no API key"):
        r.complete(tier="light", system="s", messages=[{"role": "user", "content": "x"}],
                   output_type=Out, agent="a")
