from __future__ import annotations

import asyncio
import threading

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.ports.tasks import TaskRecord
from mcp_memory.core.task_results import TaskRunResultSource
from mcp_memory.core.task_worker import RuntimeTaskWorker
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue

pytestmark = pytest.mark.medium

_RECURRING_NAME = "sweeper"


class _HeldAfterCompleteQueue(PostgresTaskQueue):
    """Pause one completion after its commit, before the worker resumes."""

    def __init__(self, manager: PostgresConnectionManager) -> None:
        super().__init__(manager)
        self.hold_entered = threading.Event()
        self.poll_observed_completed = threading.Event()
        self.release = threading.Event()

    def complete(
        self,
        task_id: str,
        completed_at: float | None = None,
        run_result: TaskRunResultSource = None,
        execution_epoch: int | None = None,
    ) -> TaskRecord:
        record = super().complete(task_id, completed_at, run_result, execution_epoch)
        self.hold_entered.set()
        self.release.wait(timeout=10)
        return record

    def get_task(self, task_id: str) -> TaskRecord:
        record = super().get_task(task_id)
        if self.hold_entered.is_set() and record.status == "completed":
            self.poll_observed_completed.set()
        return record


@pytest.mark.asyncio
async def test_poll_seeing_own_completion_lets_follow_up_be_scheduled(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """A recurring attempt observed as completed by the poll still schedules its successor.

    The poll must wait for its own attempt rather than cancel it between
    completion and follow-up; a cancel there loses the successor.
    """
    queue = _HeldAfterCompleteQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue)
    worker = RuntimeTaskWorker(
        ctx,
        handlers={_RECURRING_NAME: lambda _ctx, _task: {}},
        poll_interval_seconds=0.01,
        abandoned_recovery_interval_seconds=0.01,
    )
    queue.enqueue(_RECURRING_NAME, available_at=0.0, task_id="recurring-attempt")
    claimed = queue.claim_next(now=1.0)
    assert claimed is not None

    attempt = asyncio.create_task(worker._process_task_with_reconciliation(claimed))
    assert await asyncio.to_thread(queue.poll_observed_completed.wait, 10)
    queue.release.set()
    await asyncio.wait_for(attempt, 10)

    successors = queue.list_open_tasks_any_workspace(_RECURRING_NAME)
    assert len(successors) == 1
    assert successors[0].id != "recurring-attempt"


class _FailingReconcileWorker(RuntimeTaskWorker):
    def _reconcile_terminal_task_state(self, task: TaskRecord) -> None:
        raise RuntimeError("reconcile failed")


@pytest.mark.asyncio
async def test_successor_is_scheduled_even_when_terminal_reconciliation_fails(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """A recurring success schedules its successor before terminal reconciliation runs.

    Reconciliation failing after completion must not drop the recurring chain.
    """
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue)
    worker = _FailingReconcileWorker(
        ctx,
        handlers={_RECURRING_NAME: lambda _ctx, _task: {}},
        poll_interval_seconds=0.01,
    )
    queue.enqueue(_RECURRING_NAME, available_at=0.0, task_id="recurring-attempt")
    claimed = queue.claim_next(now=1.0)
    assert claimed is not None

    with pytest.raises(RuntimeError, match="reconcile failed"):
        await worker._process_task(claimed)

    successors = queue.list_open_tasks_any_workspace(_RECURRING_NAME)
    assert len(successors) == 1
    assert successors[0].id != "recurring-attempt"
