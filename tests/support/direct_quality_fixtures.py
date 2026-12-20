from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

from mcp_memory.core.ports.tasks import TaskRecord


class DirectSearchStub:
    def __init__(self, records=(), epochs=None) -> None:
        self.records = list(records)
        self.epochs = dict(epochs or {})
        self.calls: list[str] = []

    def search_memories_for_maintenance(self, query: str, *, limit: int = 50):
        self.calls.append(query)
        return self.records[:limit]

    def get_search_epochs(self):
        return self.epochs


class EvidenceRepository:
    def __init__(self) -> None:
        self.values = []

    def put_quality_evidence(self, evidence):
        self.values.append(evidence)
        return evidence


def make_run_stub():
    return SimpleNamespace(
        run_id=uuid4(),
        policy_version="test",
        frontier_key="direct:test",
        selector_strategy="direct",
    )


def make_direct_task() -> TaskRecord:
    return TaskRecord(
        id="task-1",
        task_name="memory_curator",
        data={},
        workspace_id=None,
        status="running",
        priority=100,
        retries_count=0,
        max_retries=3,
        created_at=0.0,
        updated_at=0.0,
        available_at=0.0,
        claimed_at=None,
        started_at=None,
        completed_at=None,
        last_error=None,
        execution_epoch=2,
    )


def make_direct_evidence() -> SimpleNamespace:
    memory_id = uuid4()
    return SimpleNamespace(
        evidence_id="evidence-1",
        operation="rewrite_memory",
        outcome="applied_verified",
        completed_at=datetime.now(UTC),
        payload={},
        deltas=(
            SimpleNamespace(
                kind="record",
                entity_id=str(memory_id),
                before_exists=True,
                after_exists=True,
                transition="updated",
                before_revision="before",
                after_revision="after",
                snapshot={"id": str(memory_id)},
            ),
        ),
    )
