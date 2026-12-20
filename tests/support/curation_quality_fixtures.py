from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

from mcp_memory.core.curation_models import CurationRunOutcome
from mcp_memory.curation_records import (
    CurationActionReceipt,
    CurationReceiptState,
    CurationRun,
    CurationRunState,
)


@dataclass
class SearchStub:
    contexts: list[object]
    calls: list[str] | None = None

    def search_memories_for_maintenance(self, query: str, *, limit: int = 50) -> list[object]:
        if self.calls is None:
            self.calls = []
        self.calls.append(query)
        return self.contexts[:limit]


def make_run(run_id=None, *, created_at: datetime | None = None) -> CurationRun:
    return CurationRun(
        run_id=run_id or uuid4(),
        frontier_key="frontier",
        context_fingerprint="context",
        state=CurationRunState.TERMINAL,
        outcome=CurationRunOutcome.APPLIED,
        created_at=created_at or datetime.now(UTC),
    )


def make_receipt(run_id, *, status=CurationReceiptState.VERIFIED, event_id=None, applied_at=None):
    return CurationActionReceipt(
        run_id=run_id,
        action_id=uuid4(),
        operation="rewrite_memory",
        affected_ids=[uuid4()],
        status=status,
        mutation_event_id=event_id,
        intent_hash="intent",
        applied_at=applied_at,
    )


def make_context(memory_id: str, *, content: str = "after") -> object:
    return SimpleNamespace(
        record=SimpleNamespace(
            id=memory_id,
            title="title",
            summary="summary",
            content=content,
            tags=["tag"],
        )
    )
