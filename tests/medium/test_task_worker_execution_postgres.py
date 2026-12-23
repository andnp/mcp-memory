from __future__ import annotations

import asyncio
import threading

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.task_handlers import SYSTEM1_INGEST_TASK_NAME
from mcp_memory.core.task_worker import RuntimeTaskWorker
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_journal import PostgresSystem1Journal
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue

pytestmark = pytest.mark.medium


@pytest.mark.asyncio
async def test_runtime_task_worker_runs_sync_handlers_off_loop(postgres_manager: PostgresConnectionManager) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    thread_ids: list[int] = []
    main_thread_id = threading.get_ident()

    def sync_handler(ctx: ApplicationContext, task) -> None:
        thread_ids.append(threading.get_ident())

    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue)
    task = queue.enqueue(
        "sync-task",
        available_at=0.0,
        task_id="sync-task",
    )
    claimed = queue.claim_next(now=1.0)
    assert claimed is not None

    worker = RuntimeTaskWorker(
        ctx,
        handlers={"sync-task": sync_handler},
        poll_interval_seconds=0.01,
    )

    await worker._process_task(claimed)

    completed = queue.get_task(task.id)
    assert completed.status == "completed"
    assert thread_ids
    assert thread_ids[0] != main_thread_id


@pytest.mark.asyncio
async def test_runtime_task_worker_retries_and_dead_letters_failures(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    attempts: list[str] = []

    def fail_task(ctx: ApplicationContext, task) -> None:
        attempts.append(task.id)
        raise RuntimeError("boom")

    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue)
    task = queue.enqueue(
        "failing-task",
        available_at=0.0,
        max_retries=2,
        task_id="failing-task",
    )
    worker = RuntimeTaskWorker(
        ctx,
        handlers={"failing-task": fail_task},
        poll_interval_seconds=0.01,
        retry_delay_seconds=0.0,
    )

    await worker.start()
    for _ in range(50):
        if queue.get_task(task.id).status == "failed":
            break
        await asyncio.sleep(0.01)
    await worker.stop(0.05)

    failed = queue.get_task(task.id)
    assert failed.status == "failed"
    assert failed.retries_count == 2
    assert failed.last_error == "boom"
    assert attempts == ["failing-task", "failing-task"]
    task_runs = queue.list_task_runs(task_name="failing-task")
    assert [task_run.status for task_run in task_runs] == ["failed", "retry"]


@pytest.mark.asyncio
async def test_failed_task_is_logged_as_an_error_only_when_it_gives_up(
    postgres_manager: PostgresConnectionManager,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    A failure that will be retried is a warning, and the last one is an error.
    Errors raise a health alert, so a passing problem must not trigger one.
    """
    queue = PostgresTaskQueue(postgres_manager)

    def fail_task(ctx: ApplicationContext, task) -> None:
        raise RuntimeError("boom")

    queue.enqueue("failing-task", available_at=0.0, max_retries=2, task_id="failing-task")
    worker = RuntimeTaskWorker(
        ApplicationContext(db_manager=postgres_manager, task_queue=queue),
        handlers={"failing-task": fail_task},
        retry_delay_seconds=0.0,
    )

    while (claimed := queue.claim_next()) is not None:
        await worker._process_task(claimed)

    assert queue.get_task("failing-task").status == "failed"
    failures = [record for record in caplog.records if "boom" in record.getMessage()]
    assert [record.levelname for record in failures] == ["WARNING", "ERROR"]


@pytest.mark.asyncio
async def test_runtime_task_worker_honors_exception_specific_retry_delay(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)

    class _RetryLaterError(RuntimeError):
        def __init__(self) -> None:
            super().__init__("retry later")
            self.retry_delay_seconds = 12.0

    def fail_task(ctx: ApplicationContext, task) -> None:
        raise _RetryLaterError()

    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue)
    task = queue.enqueue(
        "failing-task",
        available_at=0.0,
        max_retries=2,
        task_id="failing-task-delayed",
    )
    worker = RuntimeTaskWorker(
        ctx,
        handlers={"failing-task": fail_task},
        poll_interval_seconds=0.01,
        retry_delay_seconds=0.0,
    )

    await worker.start()
    for _ in range(50):
        if queue.get_task(task.id).status == "pending" and queue.get_task(task.id).retries_count == 1:
            break
        await asyncio.sleep(0.01)
    await worker.stop(0.05)

    failed_once = queue.get_task(task.id)
    assert failed_once.status == "pending"
    assert failed_once.retries_count == 1
    assert failed_once.available_at == pytest.approx(failed_once.updated_at + 12.0)


@pytest.mark.asyncio
async def test_runtime_task_worker_dead_letters_unknown_tasks(postgres_manager: PostgresConnectionManager) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue)
    task = queue.enqueue(
        "unknown-task",
        available_at=0.0,
        max_retries=5,
        task_id="unknown-task",
    )
    worker = RuntimeTaskWorker(ctx, handlers={}, poll_interval_seconds=0.01)

    await worker.start()
    for _ in range(20):
        if queue.get_task(task.id).status == "failed":
            break
        await asyncio.sleep(0.01)
    await worker.stop(0.05)

    failed = queue.get_task(task.id)
    assert failed.status == "failed"
    assert failed.retries_count == 5
    assert failed.last_error == "No task handler registered for unknown-task"


@pytest.mark.asyncio
async def test_runtime_task_worker_claims_tasks_across_workspace_ids(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    seen: list[tuple[str, str | None]] = []

    def handle_shared(ctx: ApplicationContext, task) -> None:
        seen.append((task.id, task.workspace_id))

    task_a = queue.enqueue(
        "shared-task",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="task-a",
    )
    task_b = queue.enqueue(
        "shared-task",
        workspace_id="workspace-b",
        available_at=0.0,
        task_id="task-b",
    )

    worker = RuntimeTaskWorker(
        ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a"),
        handlers={"shared-task": handle_shared},
        poll_interval_seconds=0.01,
    )

    await worker.start()
    for _ in range(50):
        if queue.get_task(task_a.id).status == "completed" and queue.get_task(task_b.id).status == "completed":
            break
        await asyncio.sleep(0.01)
    await worker.stop(0.05)

    assert queue.get_task(task_a.id).status == "completed"
    assert queue.get_task(task_b.id).status == "completed"
    assert seen == [("task-a", "workspace-a"), ("task-b", "workspace-b")]


@pytest.mark.asyncio
async def test_runtime_task_worker_refreshes_missing_handler_on_demand(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    seen: list[str] = []

    def recovered_handler(ctx: ApplicationContext, task) -> None:
        seen.append(task.id)

    task = queue.enqueue(
        "memory-curator",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="refresh-handler-task",
    )
    claimed = queue.claim_next(now=1.0, workspace_id="workspace-a")
    assert claimed is not None

    worker = RuntimeTaskWorker(
        ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a"),
        handlers={},
        handler_factory=lambda: {"memory-curator": recovered_handler},
        poll_interval_seconds=0.01,
    )

    await worker._process_task(claimed)

    completed = queue.get_task(task.id)
    assert completed.status == "completed"
    assert seen == ["refresh-handler-task"]


@pytest.mark.asyncio
async def test_runtime_task_worker_does_not_reschedule_specialist_cleanup_tasks(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue)

    task = queue.enqueue(
        "specialist-cleanup",
        workspace_id=None,
        data={"workspace_id": None},
        available_at=0.0,
        task_id="specialist-cleanup-no-follow-up",
    )
    claimed = queue.claim_next(now=100.0)
    assert claimed is not None
    worker = RuntimeTaskWorker(
        ctx,
        handlers={"specialist-cleanup": lambda ctx, task: None},
        poll_interval_seconds=0.01,
    )
    completed_task = queue.complete(task.id, completed_at=140.0, run_result={})

    await worker._schedule_follow_up(claimed, completed_task)

    assert queue.find_open_task("specialist-cleanup", None) is None


@pytest.mark.asyncio
async def test_runtime_task_worker_uses_backlog_continuation_for_completed_ingest_runs(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, journal=journal)

    claimed_entry = journal.record("backlog remains after partial drain", workspace_id="workspace-a")
    task = queue.enqueue(
        SYSTEM1_INGEST_TASK_NAME,
        workspace_id="workspace-a",
        data={"workspace_id": "workspace-a"},
        available_at=0.0,
        task_id="ingest-backlog-follow-up",
    )
    claimed = queue.claim_next(now=10.0)
    assert claimed is not None
    completed = queue.complete(
        task.id,
        completed_at=20.0,
        run_result={"recoverable_entry_ids": [claimed_entry.id], "pending_remaining": 1},
    )

    backlog_calls: list[tuple[str | None, float]] = []

    def fake_continuation(task_queue, task_journal, workspace_id, *, now=None, suppression_config=None):
        del task_queue, suppression_config
        assert task_journal is journal
        backlog_calls.append((workspace_id, 0.0 if now is None else now))
        return None

    def fail_normal_schedule(*args, **kwargs):
        raise AssertionError("normal ingest scheduling should not run for backlog continuation")

    monkeypatch.setattr("mcp_memory.core.task_worker.schedule_system1_ingest_continuation", fake_continuation)
    monkeypatch.setattr("mcp_memory.core.task_worker.schedule_system1_ingest", fail_normal_schedule)

    worker = RuntimeTaskWorker(
        ctx,
        handlers={SYSTEM1_INGEST_TASK_NAME: lambda context, queued_task: None},
        poll_interval_seconds=0.01,
    )

    await worker._schedule_follow_up(
        claimed,
        completed,
        {"recoverable_entry_ids": [claimed_entry.id], "pending_remaining": 1},
    )

    assert claimed_entry.id > 0
    assert backlog_calls == [("workspace-a", 20.0)]


@pytest.mark.asyncio
async def test_runtime_task_worker_skips_backlog_continuation_when_run_consumed_nothing(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    """A run that consumed no entries must not re-enqueue itself immediately."""
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, journal=journal)

    journal.record("backlog stuck without a verdict", workspace_id="workspace-a")
    task = queue.enqueue(
        SYSTEM1_INGEST_TASK_NAME,
        workspace_id="workspace-a",
        data={"workspace_id": "workspace-a"},
        available_at=0.0,
        task_id="ingest-no-progress",
    )
    claimed = queue.claim_next(now=10.0)
    assert claimed is not None
    completed = queue.complete(
        task.id,
        completed_at=20.0,
        run_result={"recoverable_entry_ids": [], "pending_remaining": 1},
    )

    normal_calls: list[float] = []

    def fake_normal_schedule(task_queue, task_journal, workspace_id, *, now=None, suppression_config=None):
        del task_queue, task_journal, workspace_id, suppression_config
        normal_calls.append(0.0 if now is None else now)
        return None

    def fail_continuation(*args, **kwargs):
        raise AssertionError("backlog continuation should not run when no entry was consumed")

    monkeypatch.setattr("mcp_memory.core.task_worker.schedule_system1_ingest", fake_normal_schedule)
    monkeypatch.setattr("mcp_memory.core.task_worker.schedule_system1_ingest_continuation", fail_continuation)

    worker = RuntimeTaskWorker(
        ctx,
        handlers={SYSTEM1_INGEST_TASK_NAME: lambda context, queued_task: None},
        poll_interval_seconds=0.01,
    )

    await worker._schedule_follow_up(
        claimed,
        completed,
        {"recoverable_entry_ids": [], "pending_remaining": 1},
    )

    assert normal_calls == [20.0]


@pytest.mark.asyncio
async def test_runtime_task_worker_keeps_normal_ingest_scheduling_outside_backlog_continuation_path(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, journal=journal)

    journal.record("normal follow-up still uses the default scheduler", workspace_id="workspace-a")
    task = queue.enqueue(
        SYSTEM1_INGEST_TASK_NAME,
        workspace_id="workspace-a",
        data={"workspace_id": "workspace-a"},
        available_at=0.0,
        task_id="ingest-normal-follow-up",
    )
    claimed = queue.claim_next(now=10.0)
    assert claimed is not None
    completed = queue.complete(task.id, completed_at=20.0, run_result={"meaningful_actions": 1, "pending_remaining": 0})

    normal_calls: list[tuple[str | None, float]] = []

    def fake_normal_schedule(task_queue, task_journal, workspace_id, *, now=None, suppression_config=None):
        del task_queue, suppression_config
        assert task_journal is journal
        normal_calls.append((workspace_id, 0.0 if now is None else now))
        return None

    def fail_continuation(*args, **kwargs):
        raise AssertionError("backlog continuation should not run without remaining backlog")

    monkeypatch.setattr("mcp_memory.core.task_worker.schedule_system1_ingest", fake_normal_schedule)
    monkeypatch.setattr("mcp_memory.core.task_worker.schedule_system1_ingest_continuation", fail_continuation)

    worker = RuntimeTaskWorker(
        ctx,
        handlers={SYSTEM1_INGEST_TASK_NAME: lambda context, queued_task: None},
        poll_interval_seconds=0.01,
    )

    await worker._schedule_follow_up(
        claimed,
        completed,
        {"meaningful_actions": 1, "pending_remaining": 0},
    )

    assert normal_calls == [("workspace-a", 20.0)]
