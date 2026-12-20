"""Task execution attempt record shared by SQLite and Postgres attempt repositories."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskExecutionAttemptRecord:
    id: int
    task_id: str
    execution_epoch: int
    workspace_id: str | None
    task_name: str | None
    request_id: str | None
    subprocess_pid: int | None
    provider_key: str | None
    provider_name: str | None
    model_name: str | None
    status: str
    started_at: float
    last_heartbeat_at: float | None
    completed_at: float | None
    error_text: str | None
    termination_reason: str | None
