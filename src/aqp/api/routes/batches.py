"""Order batches: inspect, approve/reject (human only), submit.

Submission is exposed because the OMS itself refuses anything that lacks a recorded
human approval (or that has hard breaches).
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from aqp.api.deps import PlatformDep, UserDep, check_identity
from aqp.api.models import ApproveIn
from aqp.core.schemas import BatchStatus, OrderBatch

router = APIRouter(prefix="/batches", tags=["batches"])


def _get(platform: PlatformDep, batch_id: str) -> OrderBatch:
    batch = platform.oms.store.get_batch(batch_id)
    if batch is None:
        raise HTTPException(404, f"unknown batch {batch_id}")
    return batch


@router.get("", response_model=list[OrderBatch])
def list_batches(platform: PlatformDep, status: BatchStatus | None = None) -> list[OrderBatch]:
    return platform.oms.store.list_batches(status)


@router.get("/{batch_id}", response_model=OrderBatch)
def get_batch(batch_id: str, platform: PlatformDep) -> OrderBatch:
    return _get(platform, batch_id)


@router.post("/{batch_id}/approve", response_model=OrderBatch)
def approve(batch_id: str, body: ApproveIn, platform: PlatformDep, user: UserDep) -> OrderBatch:
    check_identity(body.approver, user)
    _get(platform, batch_id)
    return platform.oms.approve(batch_id, body.approver, body.comment)


@router.post("/{batch_id}/reject", response_model=OrderBatch)
def reject(batch_id: str, body: ApproveIn, platform: PlatformDep, user: UserDep) -> OrderBatch:
    check_identity(body.approver, user)
    _get(platform, batch_id)
    return platform.oms.reject(batch_id, body.approver, body.comment)


@router.post("/{batch_id}/submit", response_model=OrderBatch)
def submit(batch_id: str, platform: PlatformDep) -> OrderBatch:
    _get(platform, batch_id)
    return platform.oms.submit(batch_id)
