"""Factor registry (read-only)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from aqp.api.deps import PlatformDep
from aqp.api.models import FactorDetailOut
from aqp.core.schemas import FactorStatus
from aqp.factors.registry import RegistryError

router = APIRouter(prefix="/factors", tags=["factors"])


@router.get("")
def list_factors(
    platform: PlatformDep, status: FactorStatus | None = None
) -> list[dict[str, object]]:
    return [f.model_dump(mode="json") for f in platform.factor_registry.list(status)]


@router.get("/{name}", response_model=FactorDetailOut)
def get_factor(name: str, platform: PlatformDep) -> FactorDetailOut:
    try:
        spec = platform.factor_registry.get(name)
    except RegistryError as exc:
        raise HTTPException(404, str(exc)) from exc
    ev = platform.factor_registry.latest_evaluation(name)
    return FactorDetailOut(
        spec=spec.model_dump(mode="json"),
        evaluation=ev.model_dump(mode="json") if ev else None,
    )
