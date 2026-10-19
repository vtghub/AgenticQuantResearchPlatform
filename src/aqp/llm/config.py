"""Typed view of config/llm.yaml (runtime model routing for free-first LLM usage)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from aqp.core.config import Settings, get_settings
from aqp.core.errors import ConfigError

# Providers whose calls cost nothing for us (local, or free API tiers within rate limits).
FREE_PROVIDERS = frozenset({"ollama", "ollama_chat", "gemini", "groq", "openrouter"})


class TierConfig(BaseModel):
    models: list[str] = Field(min_length=1)
    temperature: float = 0.2
    max_tokens: int = 2048


class AgentConfig(BaseModel):
    tier: str
    max_steps: int = Field(default=4, ge=1, le=50)
    max_retries: int = Field(default=2, ge=0, le=10)


class LLMConfig(BaseModel):
    tiers: dict[str, TierConfig]
    agents: dict[str, AgentConfig] = Field(default_factory=dict)
    rate_limits: dict[str, float] = Field(default_factory=dict)  # requests/minute per provider
    ollama_base_url: str = "http://localhost:11434"
    cache_responses: bool = True

    def tier(self, name: str) -> TierConfig:
        try:
            return self.tiers[name]
        except KeyError as exc:
            raise ConfigError(f"unknown LLM tier '{name}'; have {sorted(self.tiers)}") from exc

    def agent(self, name: str) -> AgentConfig:
        try:
            cfg = self.agents[name]
        except KeyError as exc:  # a typo must not silently route to a different tier
            raise ConfigError(f"agent '{name}' not configured; have {sorted(self.agents)}") from exc
        self.tier(cfg.tier)  # validate the tier exists
        return cfg


def provider_of(model: str) -> str:
    """LiteLLM model ids are '<provider>/<model>'; bare ids are treated as 'openai'."""
    return model.split("/", 1)[0] if "/" in model else "openai"


def is_free(model: str) -> bool:
    return provider_of(model) in FREE_PROVIDERS


def load_llm_config(settings: Settings | None = None) -> LLMConfig:
    settings = settings or get_settings()
    raw = settings.load_yaml("llm")
    if not raw:
        raise ConfigError("config/llm.yaml is missing or empty")
    cfg = LLMConfig.model_validate(raw)
    # env override wins over YAML for the Ollama endpoint (k8s service DNS etc.)
    if settings.ollama_base_url != "http://localhost:11434":
        cfg.ollama_base_url = settings.ollama_base_url
    return cfg
