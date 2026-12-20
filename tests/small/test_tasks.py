from __future__ import annotations

import asyncio
import sqlite3
import threading
import time

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.task_handlers.maintenance_housekeeping import _resolve_workspace_id
from mcp_memory.core.task_worker import RuntimeTaskWorker
from mcp_memory.core.tasks import (
    TaskRecord,
)
from mcp_memory.storage.sqlite_task_queue import (
    SQLiteTaskQueue,
)
from mcp_memory.utils.sqlite_timeouts import SQLITE_BUSY_TIMEOUT_MILLISECONDS
from tests.small.recording_provider_usage import RecordingProviderUsage
from tests.small.recording_task_execution_attempts import RecordingTaskExecutionAttempts

pytestmark = pytest.mark.small


def test_maintenance_task_workspace_resolution_falls_back_to_task_record_field() -> None:
    task = TaskRecord(
        id="scoped-task",
        task_name="memory-curator",
        data={},
        workspace_id="workspace-a",
        status="pending",
        priority=100,
        retries_count=0,
        max_retries=3,
        created_at=1.0,
        updated_at=1.0,
        available_at=1.0,
        claimed_at=None,
        started_at=None,
        completed_at=None,
        last_error=None,
    )

    assert _resolve_workspace_id(ApplicationContext(), task) == "workspace-a"


def test_maintenance_task_workspace_resolution_prefers_task_data_override() -> None:
    task = TaskRecord(
        id="scoped-task-override",
        task_name="memory-curator",
        data={"workspace_id": "workspace-b"},
        workspace_id="workspace-a",
        status="pending",
        priority=100,
        retries_count=0,
        max_retries=3,
        created_at=1.0,
        updated_at=1.0,
        available_at=1.0,
        claimed_at=None,
        started_at=None,
        completed_at=None,
        last_error=None,
    )

    assert _resolve_workspace_id(ApplicationContext(), task) == "workspace-b"


def test_database_manager_waits_for_short_write_lock_release(db_manager) -> None:
    queue = SQLiteTaskQueue(db_manager)
    locker = sqlite3.connect(str(db_manager.db_path), check_same_thread=False, timeout=0.01)
    locker.execute("PRAGMA journal_mode=WAL;")
    locker.execute("BEGIN IMMEDIATE")

    def release_lock() -> None:
        time.sleep(0.1)
        locker.commit()
        locker.close()

    releaser = threading.Thread(target=release_lock)
    releaser.start()
    started_at = time.perf_counter()
    try:
        task = queue.enqueue("delayed-write", task_id="delayed-write")
    finally:
        releaser.join()
    elapsed_seconds = time.perf_counter() - started_at

    assert task.id == "delayed-write"
    assert elapsed_seconds >= 0.08
    assert elapsed_seconds < (SQLITE_BUSY_TIMEOUT_MILLISECONDS / 1000.0)


@pytest.mark.asyncio
async def test_runtime_task_worker_cancels_processing_after_external_terminalization(db_manager) -> None:
    queue = SQLiteTaskQueue(db_manager)
    ctx = ApplicationContext(db_manager=db_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue(
        "externally-terminalized-task",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="externally-terminalized-task",
    )

    started = asyncio.Event()
    cancelled = asyncio.Event()
    parked = asyncio.Event()

    async def blocking_handler(_ctx: ApplicationContext, queued_task: TaskRecord) -> None:
        del queued_task
        started.set()
        try:
            await parked.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    worker = RuntimeTaskWorker(
        ctx,
        handlers={"externally-terminalized-task": blocking_handler},
        poll_interval_seconds=0.01,
        abandoned_recovery_interval_seconds=0.01,
        abandoned_task_stale_after_seconds=0.0,
    )

    await worker.start()
    try:
        await asyncio.wait_for(started.wait(), timeout=1.0)
        externally_failed = queue.fail_permanently(
            task.id,
            "externally terminalized",
            failed_at=3.0,
            execution_epoch=1,
        )
        assert externally_failed.status == "failed"
        await asyncio.wait_for(cancelled.wait(), timeout=1.0)
    finally:
        parked.set()
        await worker.stop(0.05)

    terminal = queue.get_task(task.id)
    assert terminal.status == "failed"
    assert terminal.last_error == "externally terminalized"


@pytest.mark.asyncio
async def test_runtime_task_worker_finalizes_requested_cancellation_on_cancelled_error(db_manager) -> None:
    queue = SQLiteTaskQueue(db_manager)
    ctx = ApplicationContext(db_manager=db_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue(
        "cancel-me",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="cancel-me",
    )
    claimed = queue.claim_next(now=1.0, workspace_id="workspace-a")
    assert claimed is not None
    queue.request_cancel(task.id, cancelled_by="cli", reason="operator_cancelled", requested_at=2.0)

    async def cancelled_handler(ctx: ApplicationContext, task) -> None:
        raise asyncio.CancelledError

    worker = RuntimeTaskWorker(
        ctx,
        handlers={"cancel-me": cancelled_handler},
        poll_interval_seconds=0.01,
    )

    with pytest.raises(asyncio.CancelledError):
        await worker._process_task(claimed)

    cancelled = queue.get_task(task.id)
    assert cancelled.status == "cancelled"
    assert cancelled.cancellation_reason == "operator_cancelled"


@pytest.mark.asyncio
async def test_runtime_task_worker_cancels_running_tasks_interrupted_by_shutdown(db_manager) -> None:
    queue = SQLiteTaskQueue(db_manager)
    ctx = ApplicationContext(db_manager=db_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue(
        "shutdown-me",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="shutdown-me",
    )

    started = asyncio.Event()
    released = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocking_handler(_ctx: ApplicationContext, queued_task: TaskRecord) -> None:
        started.set()
        try:
            await released.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    worker = RuntimeTaskWorker(
        ctx,
        handlers={"shutdown-me": blocking_handler},
        poll_interval_seconds=0.01,
        abandoned_recovery_interval_seconds=30.0,
    )

    await worker.start()
    try:
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await worker.stop(0.05)
    finally:
        released.set()

    task_after_stop = queue.get_task(task.id)
    task_runs = queue.list_task_runs(task_id=task.id)

    assert cancelled.is_set()
    assert task_after_stop.status == "cancelled"
    assert task_after_stop.cancellation_reason == "daemon_shutdown"
    assert task_after_stop.cancelled_by == "daemon"
    assert task_after_stop.last_error == "daemon_shutdown"
    assert [task_run.status for task_run in task_runs] == ["cancelled"]
    assert task_runs[0].result == {"cancelled_by": "daemon", "reason": "daemon_shutdown"}


@pytest.mark.asyncio
async def test_runtime_task_worker_cancels_shutdown_interruption_and_reconciles_attempts_and_conversations(
    db_manager,
) -> None:
    queue = SQLiteTaskQueue(db_manager)
    provider_usage = RecordingProviderUsage()
    attempt_repository = RecordingTaskExecutionAttempts()
    ctx = ApplicationContext(
        db_manager=db_manager,
        task_queue=queue,
        task_execution_attempts=attempt_repository,
        provider_usage=provider_usage,
        workspace_id="workspace-a",
    )
    task = queue.enqueue(
        "shutdown-me-with-provider",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="shutdown-me-with-provider",
    )

    started = asyncio.Event()
    released = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocking_handler(_ctx: ApplicationContext, queued_task: TaskRecord) -> None:
        queue.set_running_process(
            queued_task.id,
            subprocess_pid=9999,
            request_id="req-shutdown-retry",
            updated_at=2.0,
            execution_epoch=queued_task.execution_epoch,
        )
        attempt_repository.start_attempt(
            task_id=queued_task.id,
            execution_epoch=queued_task.execution_epoch,
            task_name=queued_task.task_name,
            request_id="req-shutdown-retry",
            subprocess_pid=9999,
            provider_key="gemini-cli",
            provider_name="Gemini CLI",
            model_name="gemini-3-flash-preview",
            started_at=2.0,
        )
        provider_usage.record_conversation(
            request_id="req-shutdown-retry",
            attempt=1,
            task_name=queued_task.task_name,
            task_id=queued_task.id,
            provider_key="gemini-cli",
            provider_name="Gemini CLI",
            model_name="gemini-3-flash-preview",
            subprocess_pid=9999,
            prompt_text="do work",
            response_text="",
            parsed=None,
            status="running",
            error_text=None,
            started_at=2.0,
            completed_at=2.0,
        )
        started.set()
        try:
            await released.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    worker = RuntimeTaskWorker(
        ctx,
        handlers={"shutdown-me-with-provider": blocking_handler},
        poll_interval_seconds=0.01,
        abandoned_recovery_interval_seconds=30.0,
    )

    await worker.start()
    try:
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await worker.stop(0.05)
    finally:
        released.set()

    task_after_stop = queue.get_task(task.id)
    attempt = attempt_repository.get_attempt(task_id=task.id, execution_epoch=1)
    conversation = provider_usage.get_conversation("req-shutdown-retry")[0]

    assert cancelled.is_set()
    assert task_after_stop.status == "cancelled"
    assert task_after_stop.cancellation_reason == "daemon_shutdown"
    assert task_after_stop.cancelled_by == "daemon"
    assert task_after_stop.last_error == "daemon_shutdown"
    assert attempt.status == "cancelled"
    assert attempt.termination_reason == "task_cancelled"
    assert attempt.error_text == "daemon_shutdown"
    assert conversation.status == "cancelled"
    assert conversation.error_text == "daemon_shutdown"

