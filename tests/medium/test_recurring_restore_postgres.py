from __future__ import annotations

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.maintenance_idle import AUTONOMOUS_MAINTENANCE_IDLE_THRESHOLD_SECONDS
from mcp_memory.core.task_handlers import CURATOR_TASK_NAME, RECURRING_TASK_INTERVAL_SECONDS, SYSTEM1_INGEST_TASK_NAME
from mcp_memory.core.task_worker import RuntimeTaskWorker
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_journal import PostgresSystem1Journal
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue

pytestmark = pytest.mark.medium

_INTERVAL = RECURRING_TASK_INTERVAL_SECONDS[CURATOR_TASK_NAME]


def _worker(postgres_manager: PostgresConnectionManager, queue: PostgresTaskQueue, journal=None) -> RuntimeTaskWorker:
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, journal=journal)
    return RuntimeTaskWorker(ctx, handlers={CURATOR_TASK_NAME: lambda _ctx, _task: {}}, poll_interval_seconds=0.01)


def _complete_curator_at(queue: PostgresTaskQueue, task_id: str, completed_at: float) -> None:
    queue.enqueue(CURATOR_TASK_NAME, available_at=0.0, task_id=task_id)
    claimed = queue.claim_next(now=completed_at - 1.0)
    assert claimed is not None
    queue.complete(task_id, completed_at=completed_at, run_result={"mutations": 1})


@pytest.fixture
def no_jitter(monkeypatch) -> None:
    monkeypatch.setattr(
        "mcp_memory.core.maintenance_idle.compute_recurring_jitter_seconds",
        lambda interval_seconds: 0.0,
    )


@pytest.mark.asyncio
async def test_reconciliation_restores_recurring_successor_when_chain_is_missing(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
    no_jitter,
) -> None:
    """A completed recurring run with no open successor gets one scheduled by the pass."""
    queue = PostgresTaskQueue(postgres_manager)
    monkeypatch.setattr("mcp_memory.core.maintenance_idle.time.time", lambda: 1000.0)
    _complete_curator_at(queue, "finished-curator", completed_at=1000.0)

    await _worker(postgres_manager, queue)._run_reconciliation_pass(reason="periodic")

    restored = queue.find_open_task(CURATOR_TASK_NAME, None)
    assert restored is not None
    assert restored.status == "pending"
    assert restored.available_at == pytest.approx(1000.0 + _INTERVAL)


@pytest.mark.asyncio
async def test_repeated_passes_keep_an_open_successors_due_time(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
    no_jitter,
) -> None:
    """An overdue pending successor keeps its due time instead of moving to each pass's clock."""
    queue = PostgresTaskQueue(postgres_manager)
    worker = _worker(postgres_manager, queue)
    monkeypatch.setattr("mcp_memory.core.maintenance_idle.time.time", lambda: 1000.0)
    _complete_curator_at(queue, "finished-curator", completed_at=1000.0)
    await worker._run_reconciliation_pass(reason="periodic")
    first_open = queue.find_open_task(CURATOR_TASK_NAME, None)
    assert first_open is not None
    due_at = first_open.available_at

    monkeypatch.setattr("mcp_memory.core.maintenance_idle.time.time", lambda: 1000.0 + 5 * _INTERVAL)
    await worker._run_reconciliation_pass(reason="periodic")

    open_tasks = queue.list_open_tasks_any_workspace(CURATOR_TASK_NAME)
    assert len(open_tasks) == 1
    assert open_tasks[0].available_at == pytest.approx(due_at)


@pytest.mark.asyncio
async def test_reconciliation_does_not_duplicate_a_running_recurring_task(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
    no_jitter,
) -> None:
    """A recurring task that is running counts as the successor, so no second one is queued."""
    queue = PostgresTaskQueue(postgres_manager)
    monkeypatch.setattr("mcp_memory.core.maintenance_idle.time.time", lambda: 1000.0)
    queue.enqueue(CURATOR_TASK_NAME, available_at=0.0, task_id="running-curator")
    assert queue.claim_next(now=1000.0) is not None

    await _worker(postgres_manager, queue)._run_reconciliation_pass(reason="periodic")

    open_tasks = queue.list_open_tasks_any_workspace(CURATOR_TASK_NAME)
    assert [task.id for task in open_tasks] == ["running-curator"]


@pytest.mark.asyncio
async def test_reconciliation_respects_an_idle_pause(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
    no_jitter,
) -> None:
    """A recurring run paused for idleness is not restored while the pause still holds."""
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)
    idle_now = 100.0 + AUTONOMOUS_MAINTENANCE_IDLE_THRESHOLD_SECONDS + 1.0
    monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda: 100.0)
    journal.record("last thought", workspace_id="workspace-a")
    monkeypatch.setattr("mcp_memory.core.maintenance_idle.time.time", lambda: idle_now)

    queue.enqueue(
        CURATOR_TASK_NAME,
        data={"workspace_id": None, "trigger": "recurring_follow_up", "interval_seconds": _INTERVAL},
        available_at=0.0,
        task_id="idle-curator",
    )
    claimed = queue.claim_next(now=idle_now)
    assert claimed is not None
    worker = _worker(postgres_manager, queue, journal=journal)
    await worker._process_task(claimed)
    assert queue.list_task_runs(task_id="idle-curator")[0].result["paused_for_idle"] is True

    await worker._run_reconciliation_pass(reason="periodic")

    assert queue.find_open_task(CURATOR_TASK_NAME, None) is None


@pytest.mark.asyncio
async def test_reconciliation_queues_ingest_when_thoughts_are_pending_and_none_is_open(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    """Pending thoughts whose ingest run was interrupted queue exactly one new ingest task."""
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)
    monkeypatch.setattr("mcp_memory.core.system1_scheduling.time.time", lambda: 1000.0)
    journal.record("pending thought", workspace_id="workspace-a")
    queue.enqueue(SYSTEM1_INGEST_TASK_NAME, available_at=0.0, task_id="interrupted-ingest")
    claimed = queue.claim_next(now=1000.0)
    assert claimed is not None
    queue.request_cancel(claimed.id, cancelled_by="daemon", reason="daemon_shutdown")
    queue.finalize_cancellation(claimed.id, cancelled_at=1000.0, execution_epoch=claimed.execution_epoch)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, journal=journal)
    worker = RuntimeTaskWorker(ctx, handlers={}, poll_interval_seconds=0.01)

    await worker._run_reconciliation_pass(reason="periodic")

    open_ingest = queue.list_open_tasks_any_workspace(SYSTEM1_INGEST_TASK_NAME)
    assert len(open_ingest) == 1
    assert open_ingest[0].id != "interrupted-ingest"


@pytest.mark.asyncio
async def test_repeated_passes_leave_an_open_ingest_task_untouched(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    """An open ingest task keeps its due time, so the pass never reschedules a queued run."""
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)
    journal.record("pending thought", workspace_id="workspace-a")
    queue.enqueue(SYSTEM1_INGEST_TASK_NAME, available_at=1500.0, task_id="open-ingest")
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, journal=journal)
    worker = RuntimeTaskWorker(ctx, handlers={}, poll_interval_seconds=0.01)

    monkeypatch.setattr("mcp_memory.core.system1_scheduling.time.time", lambda: 1000.0)
    await worker._run_reconciliation_pass(reason="periodic")
    monkeypatch.setattr("mcp_memory.core.system1_scheduling.time.time", lambda: 5000.0)
    await worker._run_reconciliation_pass(reason="periodic")

    open_ingest = queue.list_open_tasks_any_workspace(SYSTEM1_INGEST_TASK_NAME)
    assert [task.id for task in open_ingest] == ["open-ingest"]
    assert open_ingest[0].available_at == pytest.approx(1500.0)


@pytest.mark.asyncio
async def test_reconciliation_queues_nothing_without_pending_thoughts(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """With no pending thoughts the pass schedules no ingest task."""
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, journal=journal)
    worker = RuntimeTaskWorker(ctx, handlers={}, poll_interval_seconds=0.01)

    await worker._run_reconciliation_pass(reason="periodic")

    assert queue.find_open_task_any_workspace(SYSTEM1_INGEST_TASK_NAME) is None
