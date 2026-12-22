from __future__ import annotations

import asyncio
import logging
import time

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.task_handlers import CURATOR_TASK_NAME, SYSTEM1_INGEST_TASK_NAME
from mcp_memory.core.task_worker import RuntimeTaskWorker
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_journal import PostgresSystem1Journal
from mcp_memory.storage.postgres_provider_usage_store import PostgresProviderUsageRepository
from mcp_memory.storage.postgres_task_execution_store import PostgresTaskExecutionAttemptRepository
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue

pytestmark = pytest.mark.medium


@pytest.mark.asyncio
async def test_runtime_task_worker_recovers_abandoned_running_tasks_on_start(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue(
        "orphaned-task",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="orphaned-task",
    )
    assert queue.claim_next(now=1.0, workspace_id="workspace-a") is not None

    worker = RuntimeTaskWorker(
        ctx,
        handlers={"orphaned-task": lambda ctx, task: None},
        poll_interval_seconds=0.01,
        abandoned_task_stale_after_seconds=0.0,
    )

    await worker.start()
    for _ in range(20):
        if queue.get_task(task.id).status == "completed":
            break
        await asyncio.sleep(0.01)
    await worker.stop(0.05)

    assert queue.get_task(task.id).status == "completed"


@pytest.mark.asyncio
async def test_runtime_task_worker_releases_orphaned_journal_claims_on_start(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, journal=journal, workspace_id="workspace-a")
    task = queue.enqueue(
        "orphaned-task",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="orphaned-task",
    )
    assert queue.claim_next(now=1.0, workspace_id="workspace-a") is not None

    entry = journal.record("orphaned claimed thought", workspace_id="workspace-a")
    claimed = journal.claim_pending(task_id=task.id, limit=1, workspace_id="workspace-a", claimed_at=2.0)
    assert [item.id for item in claimed] == [entry.id]

    worker = RuntimeTaskWorker(
        ctx,
        handlers={"orphaned-task": lambda ctx, task: None},
        poll_interval_seconds=0.01,
        abandoned_task_stale_after_seconds=0.0,
    )

    await worker.start()
    for _ in range(20):
        if queue.get_task(task.id).status == "completed":
            break
        await asyncio.sleep(0.01)
    await worker.stop(0.05)

    assert queue.get_task(task.id).status == "completed"
    assert [pending.id for pending in journal.get_pending(workspace_id="workspace-a")] == [entry.id]


@pytest.mark.asyncio
async def test_runtime_task_worker_logs_unchanged_overdue_pending_tasks_once(
    postgres_manager: PostgresConnectionManager,
    caplog: pytest.LogCaptureFixture,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    overdue = queue.enqueue(
        "overdue-pending-task",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="overdue-pending-task",
    )
    worker = RuntimeTaskWorker(
        ctx,
        handlers={"overdue-pending-task": lambda context, queued_task: None},
        poll_interval_seconds=0.01,
        abandoned_task_stale_after_seconds=60.0,
    )

    with caplog.at_level(logging.INFO):
        await worker._run_reconciliation_pass(now=120.0, reason="periodic")
        await worker._run_reconciliation_pass(now=121.0, reason="periodic")

    matching_messages = [
        record for record in caplog.records if record.message == "Runtime reconciliation pass completed"
    ]

    assert overdue.id == "overdue-pending-task"
    assert len(matching_messages) == 1
    assert matching_messages[0].__dict__["overdue_pending_count"] == 1
    assert matching_messages[0].__dict__["overdue_pending_task_ids"] == [overdue.id]


@pytest.mark.asyncio
async def test_runtime_task_worker_preflights_curator_provider_startup(
    postgres_manager: PostgresConnectionManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    task = queue.enqueue(
        CURATOR_TASK_NAME,
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="curator-provider-preflight-task",
    )
    claimed = queue.claim_next(now=1.0, workspace_id="workspace-a")
    assert claimed is not None

    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    observed_preflight_ids: list[str | None] = []

    def handler(context, queued_task):
        observed_preflight_ids.append(queue.get_task(queued_task.id).active_request_id)
        return {"summary": "ok"}

    worker = RuntimeTaskWorker(
        ctx,
        handlers={CURATOR_TASK_NAME: handler},
        abandoned_task_stale_after_seconds=1.0,
        curator_provider_startup_grace_seconds=30.0,
    )
    monkeypatch.setattr("mcp_memory.core.task_worker.time.time", lambda: 100.0)

    await worker._process_task(claimed)

    completed = queue.get_task(task.id)
    assert completed.status == "completed"
    assert completed.active_request_id is None
    assert observed_preflight_ids and observed_preflight_ids[0] is not None
    assert observed_preflight_ids[0].startswith("curator-provider-preflight:")
    run = queue.list_task_runs(task_id=task.id)[0]
    assert run.status == "completed"


@pytest.mark.asyncio
async def test_runtime_task_worker_preserves_curator_startup_across_reconciliation(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    task = queue.enqueue(
        CURATOR_TASK_NAME,
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="curator-startup-window-task",
    )
    claimed = queue.claim_next(now=1.0, workspace_id="workspace-a")
    assert claimed is not None
    queue.set_running_process(
        task.id,
        subprocess_pid=None,
        request_id="curator-provider-preflight:1:100.0",
        updated_at=100.0,
        execution_epoch=claimed.execution_epoch,
    )

    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    worker = RuntimeTaskWorker(
        ctx,
        handlers={CURATOR_TASK_NAME: lambda context, queued_task: None},
        abandoned_task_stale_after_seconds=10.0,
        curator_provider_startup_grace_seconds=30.0,
    )

    await worker._run_reconciliation_pass(now=110.0, reason="startup")

    running = queue.get_task(task.id)
    assert running.status == "running"
    assert running.active_request_id == "curator-provider-preflight:1:100.0"
    assert running.updated_at == pytest.approx(110.0)


@pytest.mark.asyncio
async def test_runtime_task_worker_keeps_curator_preparation_alive_without_provider_attempt(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    task = queue.enqueue(
        CURATOR_TASK_NAME,
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="curator-preparation-window-task",
    )
    claimed = queue.claim_next(now=1.0, workspace_id="workspace-a")
    assert claimed is not None
    queue.set_running_process(
        task.id,
        subprocess_pid=None,
        request_id="curator-provider-preflight:1:100.0",
        updated_at=100.0,
        execution_epoch=claimed.execution_epoch,
    )

    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    worker = RuntimeTaskWorker(
        ctx,
        handlers={CURATOR_TASK_NAME: lambda context, queued_task: None},
        abandoned_task_stale_after_seconds=10.0,
        curator_provider_startup_grace_seconds=20.0,
    )
    worker._owned_task_attempts.add((task.id, claimed.execution_epoch))

    await worker._run_reconciliation_pass(now=130.0, reason="worker_loop", include_owned_task=True)

    running = queue.get_task(task.id)
    assert running.status == "running"
    assert running.active_request_id == "curator-provider-preflight:1:100.0"
    assert queue.list_task_runs(task_id=task.id) == []


@pytest.mark.asyncio
async def test_runtime_task_worker_recovers_abandoned_curator_preparation_without_provider_attempt(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    task = queue.enqueue(
        CURATOR_TASK_NAME,
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="abandoned-curator-preparation-task",
    )
    claimed = queue.claim_next(now=1.0, workspace_id="workspace-a")
    assert claimed is not None
    queue.set_running_process(
        task.id,
        subprocess_pid=None,
        request_id="curator-provider-preflight:1:100.0",
        updated_at=100.0,
        execution_epoch=claimed.execution_epoch,
    )

    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    worker = RuntimeTaskWorker(
        ctx,
        handlers={CURATOR_TASK_NAME: lambda context, queued_task: None},
        abandoned_task_stale_after_seconds=10.0,
        curator_provider_startup_grace_seconds=20.0,
    )

    await worker._run_reconciliation_pass(now=130.0, reason="startup")

    recovered = queue.get_task(task.id)
    assert recovered.status == "pending"
    assert recovered.last_error == "Task was abandoned without an active provider subprocess"


@pytest.mark.asyncio
async def test_runtime_task_worker_retries_stale_curator_startup_with_auditable_reason(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    attempt_repository = PostgresTaskExecutionAttemptRepository(postgres_manager, workspace_id="workspace-a")
    task = queue.enqueue(
        CURATOR_TASK_NAME,
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="curator-stale-startup-task",
    )
    claimed = queue.claim_next(now=1.0, workspace_id="workspace-a")
    assert claimed is not None
    queue.set_running_process(
        task.id,
        subprocess_pid=None,
        request_id="curator-provider-preflight:1:100.0",
        updated_at=100.0,
        execution_epoch=claimed.execution_epoch,
    )
    attempt_repository.start_attempt(
        task_id=task.id,
        execution_epoch=claimed.execution_epoch,
        task_name=CURATOR_TASK_NAME,
        request_id="curator-provider-request",
        subprocess_pid=None,
        provider_key="copilot-mini",
        provider_name="Copilot SDK Agentic",
        model_name="gpt-5-mini",
        started_at=100.0,
    )

    ctx = ApplicationContext(
        db_manager=postgres_manager,
        task_queue=queue,
        task_execution_attempts=attempt_repository,
        workspace_id="workspace-a",
    )
    worker = RuntimeTaskWorker(
        ctx,
        handlers={CURATOR_TASK_NAME: lambda context, queued_task: None},
        retry_delay_seconds=45.0,
        abandoned_task_stale_after_seconds=10.0,
        curator_provider_startup_grace_seconds=20.0,
    )

    await worker._run_reconciliation_pass(now=130.0, reason="periodic")

    retried = queue.get_task(task.id)
    attempt = attempt_repository.get_attempt(task_id=task.id, execution_epoch=claimed.execution_epoch)
    run = queue.list_task_runs(task_id=task.id)[0]
    assert retried.status == "pending"
    assert retried.last_error == (
        "Curator provider startup became stale before an active provider subprocess was observed"
    )
    assert retried.available_at == pytest.approx(retried.updated_at + 45.0)
    assert run.status == "retry"
    assert attempt.status == "error"
    assert attempt.termination_reason == "curator_provider_startup_timeout"


@pytest.mark.asyncio
async def test_runtime_task_worker_only_excludes_owned_task_epoch(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue(
        "epoch-mismatch-task",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="epoch-mismatch-task",
    )
    claimed = queue.claim_next(now=1.0, workspace_id="workspace-a")
    assert claimed is not None

    worker = RuntimeTaskWorker(
        ctx,
        handlers={"epoch-mismatch-task": lambda context, queued_task: None},
        abandoned_task_stale_after_seconds=10.0,
    )
    worker._owned_task_attempts.add((task.id, claimed.execution_epoch + 1))

    await worker._run_reconciliation_pass(now=100.0, reason="epoch-mismatch")

    recovered = queue.get_task(task.id)
    assert recovered.status == "pending"
    assert recovered.last_error == "Task was abandoned without an active provider subprocess"


@pytest.mark.asyncio
async def test_runtime_task_worker_periodic_reconciliation_finalizes_stale_running_conversations(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    repository = PostgresProviderUsageRepository(postgres_manager, workspace_id="workspace-a")
    ctx = ApplicationContext(
        db_manager=postgres_manager,
        task_queue=queue,
        provider_usage=repository,
        workspace_id="workspace-a",
    )
    task = queue.enqueue(
        SYSTEM1_INGEST_TASK_NAME,
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="stale-running-conversation-task",
    )
    assert queue.claim_next(now=1.0, workspace_id="workspace-a") is not None
    failed_task = queue.fail_permanently(task.id, "Provider subprocess exited unexpectedly", failed_at=2.0)
    repository.record_conversation(
        request_id="req-stale-running-conversation",
        attempt=1,
        task_name=SYSTEM1_INGEST_TASK_NAME,
        task_id=task.id,
        provider_key="gemini-cli",
        provider_name="Gemini CLI",
        model_name="gemini-3-flash-preview",
        subprocess_pid=9999,
        prompt_text="ingest pending thoughts",
        response_text="",
        parsed=None,
        status="running",
        error_text=None,
        started_at=1.0,
        completed_at=1.0,
    )

    worker = RuntimeTaskWorker(
        ctx,
        handlers={SYSTEM1_INGEST_TASK_NAME: lambda context, queued_task: None},
        poll_interval_seconds=0.01,
        abandoned_recovery_interval_seconds=0.01,
        abandoned_task_stale_after_seconds=0.0,
    )

    await worker.start()
    try:
        for _ in range(100):
            conversation = repository.get_conversation("req-stale-running-conversation")[0]
            if conversation.status == "error":
                break
            await asyncio.sleep(0.01)
    finally:
        await worker.stop(0.05)

    conversation = repository.get_conversation("req-stale-running-conversation")[0]

    assert failed_task.status == "failed"
    assert conversation.status == "error"
    assert conversation.error_text == "Provider subprocess exited unexpectedly"
    assert conversation.reason_category == "recovery"
    assert conversation.reason_code == "task_failed"


@pytest.mark.asyncio
async def test_runtime_task_worker_does_not_recover_a_task_it_is_still_claiming(
    postgres_manager: PostgresConnectionManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reconciliation pass that runs while a claim returns leaves the new task to its claimer."""
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue("slow-claim-task", workspace_id="workspace-a", available_at=0.0)
    claim_next = queue.claim_next
    finished = asyncio.Event()
    epochs: list[int] = []

    def slow_claim_next():
        claimed = claim_next()
        if claimed is not None:
            time.sleep(0.2)
        return claimed

    async def handler(ctx: ApplicationContext, task) -> None:
        epochs.append(task.execution_epoch)
        finished.set()

    monkeypatch.setattr(queue, "claim_next", slow_claim_next)
    worker = RuntimeTaskWorker(
        ctx,
        handlers={"slow-claim-task": handler},
        poll_interval_seconds=0.01,
        abandoned_recovery_interval_seconds=0.01,
        abandoned_task_stale_after_seconds=0.0,
    )

    await worker.start()
    try:
        await asyncio.wait_for(finished.wait(), timeout=10.0)
    finally:
        await worker.stop(1.0)

    assert epochs == [1]
    assert queue.get_task(task.id).retries_count == 0


@pytest.mark.asyncio
async def test_runtime_task_worker_does_not_recover_owned_stalled_task_and_drains_queue(
    postgres_manager: PostgresConnectionManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    stalled_task = queue.enqueue(
        SYSTEM1_INGEST_TASK_NAME,
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="stalled-ingest-task",
    )
    follow_up_task = queue.enqueue(
        "after-task",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="after-stalled-ingest-task",
    )
    started = asyncio.Event()
    cancelled = asyncio.Event()
    parked = asyncio.Event()
    completed: list[str] = []

    async def stalled_handler(ctx: ApplicationContext, task) -> None:
        queue.set_running_process(
            task.id,
            subprocess_pid=9999,
            request_id="req-stalled-ingest",
            updated_at=2.0,
            execution_epoch=task.execution_epoch,
        )
        started.set()
        try:
            await parked.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    def follow_up_handler(ctx: ApplicationContext, task) -> None:
        completed.append(task.id)

    monkeypatch.setattr("mcp_memory.core.tasks._is_process_alive", lambda pid: False)
    worker = RuntimeTaskWorker(
        ctx,
        handlers={
            SYSTEM1_INGEST_TASK_NAME: stalled_handler,
            "after-task": follow_up_handler,
        },
        poll_interval_seconds=0.01,
        abandoned_recovery_interval_seconds=0.01,
        abandoned_task_stale_after_seconds=0.0,
    )

    await worker.start()
    try:
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await asyncio.sleep(0.1)
        assert queue.get_task(stalled_task.id).status == "running"
        assert queue.get_task(follow_up_task.id).status == "pending"
        assert not cancelled.is_set()
        parked.set()
        for _ in range(100):
            if queue.get_task(follow_up_task.id).status == "completed":
                break
            await asyncio.sleep(0.01)
    finally:
        parked.set()
        await worker.stop(0.05)

    assert not cancelled.is_set()
    assert queue.get_task(stalled_task.id).status == "completed"
    assert queue.get_task(follow_up_task.id).status == "completed"
    assert completed == [follow_up_task.id]
