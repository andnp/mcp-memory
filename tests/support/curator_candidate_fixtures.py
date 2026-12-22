from __future__ import annotations

from uuid import UUID

from mcp_memory.core.ports.memory import MemoryRecord
from mcp_memory.core.task_handlers.constants import CURATOR_TASK_NAME
from mcp_memory.core.tasks import TaskRecord
from mcp_memory.mutation_history import Protection


def make_record(
    memory_id: str,
    *,
    updated_at: str,
    title: str | None = None,
    tags: list[str] | None = None,
    summary: str | None = None,
    content: str | None = None,
    memory_type: str = "fact",
    metadata: dict[str, object] | None = None,
) -> MemoryRecord:
    return MemoryRecord(
        id=memory_id,
        title=title or memory_id,
        content=content or f"Durable content for {memory_id}.",
        summary=summary or f"Summary for {memory_id}.",
        type=memory_type,
        status="active",
        created_at=updated_at,
        updated_at=updated_at,
        read_count=0,
        access_score=0.0,
        last_accessed_at=None,
        last_surfaced_at=None,
        workspace_ids=["workspace-other"],
        tags=tags or [],
        metadata=metadata or {},
    )


def make_task(strategy: str | None = None) -> TaskRecord:
    return TaskRecord(
        id="curator-whole-corpus-task",
        task_name=CURATOR_TASK_NAME,
        data={} if strategy is None else {"strategy": strategy},
        workspace_id="workspace-task",
        status="running",
        priority=100,
        retries_count=0,
        max_retries=3,
        created_at=0.0,
        updated_at=0.0,
        available_at=0.0,
        claimed_at=0.0,
        started_at=0.0,
        completed_at=None,
        last_error=None,
    )


class ProtectionHistory:
    def __init__(
        self, protections: list[Protection] | None = None, *, events: dict[str, list[object]] | None = None
    ) -> None:
        self.protections = protections or []
        self.events = events or {}
        self.read_ids: list[UUID] = []

    def list_events(self, *, memory_id: UUID, limit: int):
        return self.events.get(str(memory_id), [])[:limit]

    def get_protections(self, memory_id: UUID):
        self.read_ids.append(memory_id)
        return [protection for protection in self.protections if protection.memory_id == memory_id]


class BackendRepository:
    def __init__(self, records_by_strategy: dict[str, list[MemoryRecord]]) -> None:
        self.records_by_strategy = records_by_strategy
        self.calls: list[dict[str, object]] = []
        self.by_id = {
            record.id: record
            for records in records_by_strategy.values()
            for record in records
        }

    def query_maintenance_candidates(self, strategy: str, **kwargs: object) -> list[MemoryRecord]:
        self.calls.append({"strategy": strategy, **kwargs})
        records = self.records_by_strategy.get(strategy, [])
        limit = kwargs.get("limit")
        return records[: int(limit)] if isinstance(limit, int) else records

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        return self.by_id.get(memory_id)

    def get_links(self, _memory_id: str, direction: str = "outgoing") -> list[object]:
        _ = direction
        return []

    def has_incoming_link(self, _memory_id: str, _link_type: str) -> bool:
        return False

    def count_incoming_links(self, _memory_id: str) -> int:
        return 0
