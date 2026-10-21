"""Runtime configuration (twelve-factor: everything comes from env vars / .env).

All settings use the ``AQP_`` prefix, e.g. ``AQP_DATA_DIR=/data``.
YAML files under ``config/`` hold structured, versioned policy (risk limits,
LLM routing, decision thresholds); this module only points at them.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AQP_", env_file=".env", extra="ignore")

    env: Literal["dev", "test", "staging", "prod"] = "dev"
    log_level: str = "INFO"
    log_json: bool = False

    # Storage
    data_dir: Path = Field(default=REPO_ROOT / "var" / "data")
    # Any fsspec URL works for the Parquet store, e.g. s3://bucket/aqp (needs aqp[s3]).
    store_url: str | None = None
    db_url: str = Field(default=f"sqlite:///{(REPO_ROOT / 'var' / 'aqp.sqlite').as_posix()}")

    # Policy files
    config_dir: Path = Field(default=REPO_ROOT / "config")

    # Data sources
    sec_user_agent: str = "AQP research aqp@example.com"  # SEC requires a contact UA
    fred_api_key: SecretStr | None = None

    # Agents / LLMs / decisions
    agents_enabled: bool = True
    decisions_enabled: bool = True
    llm_daily_budget_usd: float = 0.0  # 0 = free models only; paid calls are refused

    # Decision providers (opt-in; skipped when keys are absent)
    jev_api_key: SecretStr | None = None
    jev_base_url: str = "https://api.typesafe.ai/v1"
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    ollama_base_url: str = "http://localhost:11434"

    # Broker
    broker: Literal["sim", "local_paper", "alpaca_paper"] = "sim"
    sim_initial_cash: float = 1_000_000.0
    alpaca_api_key: SecretStr | None = None
    alpaca_secret_key: SecretStr | None = None

    # Execution safety
    require_order_approval: bool = True

    @property
    def store_root(self) -> str:
        return self.store_url or (self.data_dir / "store").as_posix()

    def load_yaml(self, name: str) -> dict[str, Any]:
        """Load ``config/<name>.yaml`` (returns {} if missing)."""
        path = self.config_dir / f"{name}.yaml"
        if not path.exists():
            return {}
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain a mapping")
        return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
