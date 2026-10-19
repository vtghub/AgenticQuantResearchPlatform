from __future__ import annotations

import uuid
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict

SCHEMA_VERSION = "1.0"


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class Contract(BaseModel):
    """Base for all cross-component contracts: strict, immutable-by-convention, JSON-safe."""

    model_config = ConfigDict(extra="forbid", frozen=False, validate_assignment=True)
