from __future__ import annotations

import asyncio
import threading
import time

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.journal_entries import ALL_WORKSPACES
from mcp_memory.core.ports.tasks import TaskRecord
from mcp_memory.core.system1_scheduling import schedule_system1_ingest_continuation
from mcp_memory.core.task_handlers.constants import SYSTEM1_INGEST_TASK_NAME
from mcp_memory.core.task_results import TaskRunResultSource
from mcp_memory.core.task_worker import RuntimeTaskWorker
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_journal import PostgresSystem1Journal
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue

pytestmark = pytest.mark.medium

_RECURRING_NAME = "sweeper"


class _HeldAfterCompleteQueue(PostgresTaskQueue):
    """Pause one completion after its commit, before the worker resumes."""

    def __init__(self, manager: PostgresConnectionManager) -> None:
        super().__init__(manager)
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
        self.release.wait(timeout=10)
        return record

    def get_task(self, task_id: str) -> TaskRecord:
        record = super().get_task(task_id)
        if record.status == "completed":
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


class _HeldBeforeRateLimitQueue(PostgresTaskQueue):
    """Pause ingest scheduling after it found no open task, before it writes one."""

    def __init__(self, manager: PostgresConnectionManager) -> None:
        super().__init__(manager)
        self.reached = threading.Event()
        self.release = threading.Event()

    def get_latest_successful_task_completion(self, task_name: str) -> float | None:
        self.reached.set()
        self.release.wait(timeout=10)
        return super().get_latest_successful_task_completion(task_name)


def _finish_an_ingest_run(queue: PostgresTaskQueue, journal: PostgresSystem1Journal) -> float:
    queue.enqueue(SYSTEM1_INGEST_TASK_NAME, data={}, available_at=0.0, task_id="finished-ingest")
    assert queue.claim_next(now=1.0) is not None
    journal.record("backlog thought", workspace_id="workspace-a")
    finished_at = time.time()
    queue.complete("finished-ingest", completed_at=finished_at)
    return finished_at


@pytest.mark.asyncio
async def test_a_pass_overlapping_completion_does_not_postpone_the_continuation(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """
    The backlog stays due although the pass saw no open task before the continuation existed.
    """
    queue = _HeldBeforeRateLimitQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)
    finished_at = _finish_an_ingest_run(queue, journal)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, journal=journal)
    worker = RuntimeTaskWorker(ctx, handlers={})

    reconciliation = asyncio.create_task(worker._run_reconciliation_pass(reason="periodic"))
    assert await asyncio.to_thread(queue.reached.wait, 10)
    schedule_system1_ingest_continuation(PostgresTaskQueue(postgres_manager), journal, None, now=finished_at)
    queue.release.set()
    await asyncio.wait_for(reconciliation, 10)

    [successor] = queue.list_open_tasks_any_workspace(SYSTEM1_INGEST_TASK_NAME)
    assert successor.data["trigger"] == "system1_backlog_continuation"
    assert successor.available_at == pytest.approx(finished_at)


class _HeldFollowUpJournal(PostgresSystem1Journal):
    """Pause the first journal count, which is the follow-up's, after the run is recorded as completed."""

    def __init__(self, manager: PostgresConnectionManager) -> None:
        super().__init__(manager)
        self.reached = threading.Event()
        self.release = threading.Event()

    def count_by_status(self, workspace_id: str | None | object = ALL_WORKSPACES) -> dict[str, int]:
        if not self.reached.is_set():
            self.reached.set()
            self.release.wait(timeout=10)
        return super().count_by_status(workspace_id=workspace_id)


@pytest.mark.asyncio
async def test_a_pass_waits_until_the_follow_up_of_a_completion_exists(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """
    A pass cannot schedule ingest in the gap between a completion and its follow-up.
    """
    queue = PostgresTaskQueue(postgres_manager)
    journal = _HeldFollowUpJournal(postgres_manager)
    journal.record("backlog thought", workspace_id="workspace-a")
    queue.enqueue(SYSTEM1_INGEST_TASK_NAME, data={}, available_at=0.0, task_id="ingest-attempt")
    claimed = queue.claim_next(now=1.0)
    assert claimed is not None
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, journal=journal)
    handler_result = {"pending_remaining": 1, "recoverable_entry_ids": [1]}
    worker = RuntimeTaskWorker(ctx, handlers={SYSTEM1_INGEST_TASK_NAME: lambda _ctx, _task: handler_result})

    attempt = asyncio.create_task(worker._process_task(claimed))
    assert await asyncio.to_thread(journal.reached.wait, 10)
    reconciliation = asyncio.create_task(worker._run_reconciliation_pass(reason="periodic"))
    finished, _ = await asyncio.wait({reconciliation}, timeout=1.0)
    journal.release.set()
    await asyncio.wait_for(asyncio.gather(attempt, reconciliation), 10)

    assert not finished
    [successor] = queue.list_open_tasks_any_workspace(SYSTEM1_INGEST_TASK_NAME)
    assert successor.data["trigger"] == "system1_backlog_continuation"

