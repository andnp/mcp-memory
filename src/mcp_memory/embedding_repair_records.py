"""Embedding repair queue status values and records shared by SQLite and Postgres queues."""

from __future__ import annotations

from dataclasses import dataclass

EMBEDDING_REPAIR_STATUS_PENDING = "pending"
EMBEDDING_REPAIR_STATUS_RUNNING = "running"
EMBEDDING_REPAIR_STATUS_COMPLETED = "completed"
DEFAULT_EMBEDDING_REPAIR_LEASE_TTL_SECONDS = 1800.0


@dataclass(frozen=True)
class EmbeddingRepairQueueItem:
    id: str
    memory_id: str
    workspace_id: str | None
    model_name: str
    memory_updated_at: str
    status: str
    attempt_count: int
    available_at: float
    created_at: float
    updated_at: float
    claimed_at: float | None
    completed_at: float | None
    lease_owner: str | None
    lease_expires_at: float | None
    last_error: str | None


@dataclass(frozen=True)
class EmbeddingRepairBacklogSnapshot:
    queued_count: int
    running_count: int
    oldest_queued_age_seconds: float | None
