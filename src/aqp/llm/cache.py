"""Content-addressed response cache: identical (model, messages, schema) -> identical output.

Makes agent runs reproducible and keeps free-tier quotas for genuinely new prompts.
Stored as small JSON files under ``<data_dir>/cache/llm``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def cache_key(model: str, messages: list[dict[str, str]], schema: dict[str, Any],
              temperature: float) -> str:
    payload = json.dumps({"m": model, "msgs": messages, "s": schema, "t": temperature},
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


class ResponseCache:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> str | None:
        p = self._path(key)
        if not p.exists():
            return None
        try:
            return str(json.loads(p.read_text(encoding="utf-8"))["content"])
        except (OSError, ValueError, KeyError, TypeError):
            return None  # corrupt/partial entry -> treat as a miss

    def put(self, key: str, content: str) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"content": content}, fh)
        os.replace(tmp, p)
