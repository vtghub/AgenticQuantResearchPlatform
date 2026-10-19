"""Versioned system prompts (markdown files ``<name>.<version>.md`` in this package).

Prompts are code: reviewed, versioned, and the version is stamped on every
AgentRunRecord so outputs can be traced to the exact prompt that produced them.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from aqp.core.errors import ConfigError

PROMPT_DIR = Path(__file__).parent


@lru_cache(maxsize=64)
def load_prompt(name: str, version: str = "v1") -> str:
    path = PROMPT_DIR / f"{name}.{version}.md"
    if not path.exists():
        raise ConfigError(f"prompt '{name}.{version}' not found in {PROMPT_DIR}")
    return path.read_text(encoding="utf-8").strip()
