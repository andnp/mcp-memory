from __future__ import annotations

import time
from dataclasses import replace

from mcp_memory.task_execution_records import TaskExecutionAttemptRecord


# Keyed by task and epoch. A finished attempt keeps its first terminal result, and a
# start for a different provider call (new request or PID) reopens it.
class RecordingTaskExecutionAttempts:
    def __init__(self) -> None:
        self._attempts: dict[tuple[str, int], TaskExecutionAttemptRecord] = {}
        self._next_id = 1

    def start_attempt(
        self,
        *,
        task_id: str,
        execution_epoch: int,
        task_name: str | None,
        request_id: str | None,
        subprocess_pid: int | None,
        provider_key: str | None,
        provider_name: str | None,
        model_name: str | None,
        started_at: float | None = None,
        status: str = "running",
    ) -> TaskExecutionAttemptRecord:
        key = (task_id, execution_epoch)
        existing = self._attempts.get(key)
        started = time.time() if started_at is None else started_at
        if existing is not None and existing.completed_at is None:
            merged = replace(
                existing,
                task_name=existing.task_name or task_name,
                request_id=request_id or existing.request_id,
                subprocess_pid=subprocess_pid if subprocess_pid is not None else existing.subprocess_pid,
                provider_key=existing.provider_key or provider_key,
                provider_name=existing.provider_name or provider_name,
                model_name=existing.model_name or model_name,
                status=status,
                started_at=min(existing.started_at, started),
                last_heartbeat_at=max(existing.last_heartbeat_at or started, started),
            )
            self._attempts[key] = merged
            return merged
        if existing is not None and not self._should_reopen(
            existing, request_id=request_id, subprocess_pid=subprocess_pid
        ):
            return existing
        record = TaskExecutionAttemptRecord(
            id=self._next_id if existing is None else existing.id,
            task_id=task_id,
            execution_epoch=execution_epoch,
            workspace_id=None,
            task_name=task_name,
            request_id=request_id,
            subprocess_pid=subprocess_pid,
            provider_key=provider_key,
            provider_name=provider_name,
            model_name=model_name,
            status=status,
            started_at=started,
            last_heartbeat_at=started,
            completed_at=None,
            error_text=None,
            termination_reason=None,
        )
        if existing is None:
            self._next_id += 1
        self._attempts[key] = record
        return record

    def heartbeat_attempt(
        self,
        *,
        task_id: str,
        execution_epoch: int,
        heartbeat_at: float | None = None,
        request_id: str | None = None,
        subprocess_pid: int | None = None,
    ) -> TaskExecutionAttemptRecord:
        record = self.get_attempt(task_id=task_id, execution_epoch=execution_epoch)
        if record.completed_at is not None:
            return record
        updated = replace(
            record,
            last_heartbeat_at=time.time() if heartbeat_at is None else heartbeat_at,
            request_id=record.request_id if request_id is None else request_id,
            subprocess_pid=record.subprocess_pid if subprocess_pid is None else subprocess_pid,
        )
        self._attempts[(task_id, execution_epoch)] = updated
        return updated

    def finish_attempt(
        self,
        *,
        task_id: str,
        execution_epoch: int,
        status: str,
        completed_at: float | None = None,
        request_id: str | None = None,
        subprocess_pid: int | None = None,
        error_text: str | None = None,
        termination_reason: str | None = None,
    ) -> TaskExecutionAttemptRecord:
        record = self.get_attempt(task_id=task_id, execution_epoch=execution_epoch)
        if record.completed_at is not None:
            return record
        finished = time.time() if completed_at is None else completed_at
        updated = replace(
            record,
            status=status,
            completed_at=finished,
            last_heartbeat_at=finished,
            request_id=record.request_id if request_id is None else request_id,
            subprocess_pid=record.subprocess_pid if subprocess_pid is None else subprocess_pid,
            error_text=error_text,
            termination_reason=termination_reason,
        )
        self._attempts[(task_id, execution_epoch)] = updated
        return updated

    def get_attempt(self, *, task_id: str, execution_epoch: int) -> TaskExecutionAttemptRecord:
        return self._attempts[(task_id, execution_epoch)]

    @staticmethod
    def _should_reopen(
        existing: TaskExecutionAttemptRecord,
        *,
        request_id: str | None,
        subprocess_pid: int | None,
    ) -> bool:
        if existing.completed_at is None:
            return False
        if request_id is not None and existing.request_id is not None:
            return request_id != existing.request_id
        if subprocess_pid is not None and existing.subprocess_pid is not None:
            return subprocess_pid != existing.subprocess_pid
        return True
