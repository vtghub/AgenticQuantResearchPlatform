"""Token bucket / rate limiter (fake clock) and LLM config loading."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from aqp.core.config import Settings
from aqp.core.errors import ConfigError
from aqp.llm.config import (
    AgentConfig,
    LLMConfig,
    TierConfig,
    is_free,
    load_llm_config,
    provider_of,
)
from aqp.llm.ratelimit import RateLimiter, TokenBucket


class FakeClock:
    """Injectable clock: time only moves when the test advances it or 'sleep' is called."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_bucket(clock: FakeClock, rpm: float, burst: int | None = None) -> TokenBucket:
    return TokenBucket(rpm, burst=burst, clock=clock, sleep=clock.sleep)


# --------------------------------------------------------------------- TokenBucket
def test_burst_is_granted_immediately_then_waits_are_computed() -> None:
    clock = FakeClock()
    bucket = make_bucket(clock, rpm=60, burst=2)  # 1 token per second
    assert bucket.acquire() is True
    assert bucket.acquire() is True
    assert clock.sleeps == []
    assert bucket.acquire() is True
    assert clock.sleeps == [pytest.approx(1.0)]
    assert clock.now == pytest.approx(1.0)


def test_wait_scales_with_configured_rate() -> None:
    clock = FakeClock()
    bucket = make_bucket(clock, rpm=30, burst=1)  # 0.5 tokens per second -> 2 s per token
    assert bucket.acquire() is True
    assert bucket.acquire() is True
    assert clock.sleeps == [pytest.approx(2.0)]


def test_idle_time_refills_but_never_beyond_burst() -> None:
    clock = FakeClock()
    bucket = make_bucket(clock, rpm=60, burst=2)
    bucket.acquire()
    bucket.acquire()
    clock.now += 100.0  # long idle period
    assert bucket.acquire() is True
    assert bucket.acquire() is True
    assert clock.sleeps == []
    assert bucket.acquire() is True  # capacity was capped at 2, so this one must wait
    assert clock.sleeps == [pytest.approx(1.0)]


def test_acquire_times_out_without_sleeping_when_wait_exceeds_deadline() -> None:
    clock = FakeClock()
    bucket = make_bucket(clock, rpm=60, burst=1)
    assert bucket.acquire() is True
    assert bucket.acquire(timeout=0.5) is False  # needs 1.0 s, only 0.5 s allowed
    assert clock.sleeps == []


def test_acquire_waits_when_wait_fits_inside_timeout() -> None:
    clock = FakeClock()
    bucket = make_bucket(clock, rpm=60, burst=1)
    bucket.acquire()
    assert bucket.acquire(timeout=5.0) is True
    assert clock.sleeps == [pytest.approx(1.0)]


def test_default_burst_is_derived_from_rate() -> None:
    clock = FakeClock()
    assert TokenBucket(60, clock=clock, sleep=clock.sleep).capacity == 10.0
    assert TokenBucket(10, clock=clock, sleep=clock.sleep).capacity == 1.0


def test_non_positive_rate_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        TokenBucket(0)


# -------------------------------------------------------------------- RateLimiter
def test_unknown_provider_is_unlimited() -> None:
    limiter = RateLimiter({"gemini": 10})
    assert all(limiter.acquire("openai") for _ in range(50))


def test_zero_rate_provider_is_treated_as_unlimited() -> None:
    limiter = RateLimiter({"groq": 0})
    assert all(limiter.acquire("groq") for _ in range(50))


def test_limited_provider_uses_its_bucket() -> None:
    clock = FakeClock()
    limiter = RateLimiter({"gemini": 10})
    limiter._buckets["gemini"] = make_bucket(clock, rpm=60, burst=1)
    assert limiter.acquire("gemini") is True
    assert limiter.acquire("gemini") is True
    assert clock.sleeps == [pytest.approx(1.0)]


# ------------------------------------------------------------------ provider/free
@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("ollama/qwen2.5:14b", "ollama"),
        ("gemini/gemini-2.0-flash", "gemini"),
        ("openai/gpt-x", "openai"),
        ("gpt-4o", "openai"),  # bare ids are treated as openai
    ],
)
def test_provider_of(model: str, provider: str) -> None:
    assert provider_of(model) == provider


@pytest.mark.parametrize(
    ("model", "free"),
    [
        ("ollama/test-a", True),
        ("groq/test-b", True),
        ("gemini/x", True),
        ("openrouter/x", True),
        ("openai/gpt-x", False),
        ("anthropic/claude", False),
        ("gpt-4o", False),
    ],
)
def test_is_free(model: str, free: bool) -> None:
    assert is_free(model) is free


# ---------------------------------------------------------------------- LLMConfig
def test_repo_llm_yaml_validates() -> None:
    cfg = load_llm_config()
    assert set(cfg.tiers) == {"reasoning", "coding", "light"}
    for agent_name, agent_cfg in cfg.agents.items():
        assert agent_cfg.tier in cfg.tiers, agent_name
    assert cfg.cache_responses is True
    # the default configuration must only route to free providers
    for tier in cfg.tiers.values():
        assert tier.models
        assert all(is_free(m) for m in tier.models)


def test_repo_llm_yaml_agents_cover_every_agent_name() -> None:
    cfg = load_llm_config()
    for name in ("research", "critic", "signal", "risk", "reporting", "data_triage",
                 "supervisor"):
        assert name in cfg.agents, name


def test_missing_config_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_llm_config(Settings(config_dir=tmp_path))


def test_ollama_url_env_override_wins_over_yaml(tmp_path: Path) -> None:
    (tmp_path / "llm.yaml").write_text(
        'tiers:\n  t:\n    models: ["ollama/test-a"]\n', encoding="utf-8"
    )
    default = load_llm_config(Settings(config_dir=tmp_path))
    assert default.ollama_base_url == "http://localhost:11434"
    overridden = load_llm_config(
        Settings(config_dir=tmp_path, ollama_base_url="http://ollama.svc:11434")
    )
    assert overridden.ollama_base_url == "http://ollama.svc:11434"


def test_unknown_tier_raises_config_error() -> None:
    cfg = LLMConfig(tiers={"t": TierConfig(models=["ollama/test-a"])})
    with pytest.raises(ConfigError, match="unknown LLM tier"):
        cfg.tier("nope")


def test_unknown_agent_is_a_config_error() -> None:
    cfg = LLMConfig(tiers={"light": TierConfig(models=["ollama/test-a"])})
    with pytest.raises(ConfigError):
        cfg.agent("nope")


def test_tier_requires_at_least_one_model() -> None:
    with pytest.raises(ValidationError):
        TierConfig(models=[])


def test_agent_step_and_retry_bounds_are_enforced() -> None:
    with pytest.raises(ValidationError):
        AgentConfig(tier="t", max_steps=0)
    with pytest.raises(ValidationError):
        AgentConfig(tier="t", max_retries=11)
