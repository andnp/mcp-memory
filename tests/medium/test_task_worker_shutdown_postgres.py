from __future__ import annotations

import asyncio

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.task_worker import RuntimeTaskWorker
from mcp_memory.core.tasks import TaskRecord
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_provider_usage_store import PostgresProviderUsageRepository
from mcp_memory.storage.postgres_task_execution_store import PostgresTaskExecutionAttemptRepository
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue

pytestmark = pytest.mark.medium


@pytest.mark.asyncio
async def test_runtime_task_worker_cancels_processing_after_external_terminalization(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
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
async def test_runtime_task_worker_finalizes_requested_cancellation_on_cancelled_error(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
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
async def test_runtime_task_worker_cancels_shutdown_interruption_and_reconciles_attempts_and_conversations(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    provider_usage = PostgresProviderUsageRepository(postgres_manager, workspace_id="workspace-a")
    attempt_repository = PostgresTaskExecutionAttemptRepository(postgres_manager, workspace_id="workspace-a")
    ctx = ApplicationContext(
        db_manager=postgres_manager,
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
