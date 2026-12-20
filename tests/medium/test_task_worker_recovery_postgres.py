from __future__ import annotations

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core._recovery_actions import RecoveryAction
from mcp_memory.core.task_worker import RuntimeTaskWorker
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue

pytestmark = pytest.mark.medium


def test_runtime_task_worker_recover_running_task_marks_dead_subprocess_as_retryable(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue(
        "pid-dead-task",
        workspace_id="workspace-a",
        task_id="worker-pid-dead-task",
        available_at=0.0,
    )
    claimed = queue.claim_next(now=10.0, workspace_id="workspace-a")
    assert claimed is not None
    queue.set_running_process(
        task.id,
        subprocess_pid=9999,
        request_id="req-dead",
        updated_at=12.0,
        execution_epoch=claimed.execution_epoch,
    )
    worker = RuntimeTaskWorker(
        ctx,
        handlers={},
        retry_delay_seconds=45.0,
        abandoned_task_stale_after_seconds=300.0,
    )

    monkeypatch.setattr("mcp_memory.core.tasks._is_process_alive", lambda pid: False)

    recovered = worker._recover_running_task(
        queue,
        queue.get_task(task.id),
        attempt_repository=None,
        current_time=1000.0,
    )

    assert recovered is not None
    assert recovered.task.status == "pending"
    assert recovered.task.last_error == "Provider subprocess 9999 exited unexpectedly"
    assert recovered.reconciliation_policy.is_retryable_interruption is True
    assert recovered.reconciliation_policy.termination_reason == "provider_subprocess_exited_retry"


def test_runtime_task_worker_recover_running_task_routes_requested_cancellation_to_terminal_path(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue(
        "pid-dead-task",
        workspace_id="workspace-a",
        task_id="worker-cancelled-task",
        available_at=0.0,
    )
    claimed = queue.claim_next(now=10.0, workspace_id="workspace-a")
    assert claimed is not None
    queue.set_running_process(
        task.id,
        subprocess_pid=9999,
        request_id="req-cancel",
        updated_at=12.0,
        execution_epoch=claimed.execution_epoch,
    )
    queue.request_cancel(task.id, cancelled_by="cli", reason="operator_cancelled", requested_at=20.0)
    worker = RuntimeTaskWorker(ctx, handlers={}, abandoned_task_stale_after_seconds=300.0)

    monkeypatch.setattr("mcp_memory.core.tasks._is_process_alive", lambda pid: False)

    recovered = worker._recover_running_task(
        queue,
        queue.get_task(task.id),
        attempt_repository=None,
        current_time=1000.0,
    )

    assert recovered is not None
    assert recovered.task.status == "cancelled"
    assert recovered.task.last_error == "operator_cancelled"
    assert recovered.reconciliation_policy.is_retryable_interruption is False
    assert recovered.reconciliation_policy.termination_reason is None


def test_runtime_task_worker_recover_running_task_abandoned_without_subprocess_is_retryable(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue(
        "orphaned-task",
        workspace_id="workspace-a",
        task_id="worker-orphaned-task",
        available_at=0.0,
    )
    claimed = queue.claim_next(now=10.0, workspace_id="workspace-a")
    assert claimed is not None
    worker = RuntimeTaskWorker(
        ctx,
        handlers={},
        retry_delay_seconds=45.0,
        abandoned_task_stale_after_seconds=300.0,
    )

    recovered = worker._recover_running_task(
        queue,
        queue.get_task(task.id),
        attempt_repository=None,
        current_time=1000.0,
    )

    assert recovered is not None
    assert recovered.task.status == "pending"
    assert recovered.task.last_error == "Task was abandoned without an active provider subprocess"
    assert recovered.reconciliation_policy.is_retryable_interruption is True
    assert recovered.reconciliation_policy.termination_reason == "abandoned_no_subprocess_retry"


def test_runtime_task_worker_recover_running_task_does_not_mark_retry_reason_after_retry_exhaustion(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue(
        "pid-dead-task",
        workspace_id="workspace-a",
        task_id="worker-pid-dead-terminal-task",
        available_at=0.0,
        max_retries=1,
    )
    claimed = queue.claim_next(now=10.0, workspace_id="workspace-a")
    assert claimed is not None
    queue.set_running_process(
        task.id,
        subprocess_pid=9999,
        request_id="req-dead-terminal",
        updated_at=12.0,
        execution_epoch=claimed.execution_epoch,
    )
    worker = RuntimeTaskWorker(
        ctx,
        handlers={},
        retry_delay_seconds=45.0,
        abandoned_task_stale_after_seconds=300.0,
    )

    monkeypatch.setattr("mcp_memory.core.tasks._is_process_alive", lambda pid: False)

    recovered = worker._recover_running_task(
        queue,
        queue.get_task(task.id),
        attempt_repository=None,
        current_time=1000.0,
    )

    assert recovered is not None
    assert recovered.task.status == "failed"
    assert recovered.task.retries_count == 1
    assert recovered.task.last_error == "Provider subprocess 9999 exited unexpectedly"
    assert recovered.reconciliation_policy.is_retryable_interruption is False
    assert recovered.reconciliation_policy.termination_reason is None


def test_runtime_task_worker_classifies_dead_subprocess_recovery_before_applying_queue_mutation(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue(
        "pid-dead-task",
        workspace_id="workspace-a",
        task_id="worker-pid-dead-plan-task",
        available_at=0.0,
    )
    claimed = queue.claim_next(now=10.0, workspace_id="workspace-a")
    assert claimed is not None
    queue.set_running_process(
        task.id,
        subprocess_pid=9999,
        request_id="req-dead-plan",
        updated_at=12.0,
        execution_epoch=claimed.execution_epoch,
    )
    worker = RuntimeTaskWorker(
        ctx,
        handlers={},
        retry_delay_seconds=45.0,
        abandoned_task_stale_after_seconds=300.0,
    )

    monkeypatch.setattr("mcp_memory.core.tasks._is_process_alive", lambda pid: False)

    running_task = queue.get_task(task.id)
    plan = worker._classify_running_task_recovery(
        running_task,
        attempt=None,
        current_time=1000.0,
    )

    assert plan is not None
    assert plan.action is RecoveryAction.RETRY_DEAD_SUBPROCESS
    assert plan.error_text == "Provider subprocess 9999 exited unexpectedly"
    assert plan.retry_delay_seconds == pytest.approx(45.0)
    assert queue.get_task(task.id).status == "running"

    recovered = worker._apply_running_task_recovery_plan(queue, running_task, plan)

    assert recovered.task.status == "pending"
    assert recovered.task.last_error == "Provider subprocess 9999 exited unexpectedly"
    assert recovered.reconciliation_policy.is_retryable_interruption is True
    assert recovered.reconciliation_policy.termination_reason == "provider_subprocess_exited_retry"
