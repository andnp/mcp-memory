from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from mcp_memory.core.ports.work_items import (
    EXECUTION_LANE_AGENTIC,
    WORK_FAMILY_OPERATOR_REVIEW,
    WorkItemRecordLike,
)
from mcp_memory.management.models import NerdQualityRemediationSignalPayload


def enqueue_producer_remediation_signals(
    work_items: Any,
    signals: Iterable[NerdQualityRemediationSignalPayload],
    *,
    workspace_id: str | None = None,
    priority: int = 100,
) -> tuple[WorkItemRecordLike, ...]:
    """Persist producer-defect signals using the operator-review work family."""
    records: list[WorkItemRecordLike] = []
    for signal in signals:
        payload = signal.model_dump(mode="json")
        payload.update(
            {
                "work_item_kind": "producer_remediation",
                "operator_review_required": True,
                "operator_review_reason": "repeated_producer_defect",
            }
        )
        record, _ = work_items.enqueue_unique(
            family_key=WORK_FAMILY_OPERATOR_REVIEW,
            execution_lane=EXECUTION_LANE_AGENTIC,
            workspace_id=workspace_id,
            priority=priority,
            idempotency_key=signal.idempotency_key,
            payload=payload,
        )
        records.append(record)
    return tuple(records)
