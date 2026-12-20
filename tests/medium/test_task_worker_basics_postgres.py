from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from mcp_memory.application.ports import MemorySearchPort
from mcp_memory.config import Config
from mcp_memory.context import ApplicationContext
from mcp_memory.core.ports import (
    MemoryIDResolutionPort,
    ReadCacheValidationPort,
    SearchHealthPort,
    StartupHealthPort,
)
from mcp_memory.core.task_worker import RuntimeTaskWorker
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue

pytestmark = pytest.mark.medium


@dataclass
class _TaskRuntimeContextStub:
    config: Config | None = None
    workspace_id: str | None = None
    workspace_root: Path | None = None
    session_id: str | None = None
    memory_path: Path | None = None
    db_manager: object = None
    journal: object = None
    repository: object = None
    relational_search: MemorySearchPort | None = None
    search_health: SearchHealthPort | None = None
    startup_health: StartupHealthPort | None = None
    read_cache_validation: ReadCacheValidationPort | None = None
    memory_id_resolution: MemoryIDResolutionPort | None = None
    task_queue: object = None
    curation: object = None
    curation_action_store: object = None
    curation_quality: object = None
    direct_mutation_evidence: object = None
    ai_json_provider: object = None
    ai_agent_provider: object = None
    ai_provider_registry: dict[str, object] | None = None
    provider_usage: object = None
    provider_policy_events: object = None
    task_execution_attempts: object = None
    work_items: object = None
    embedding_repair_queue: object = None
    internal_tool_call_tracker: object = None


@pytest.mark.asyncio
async def test_runtime_task_worker_accepts_structural_task_runtime_context(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    seen: list[tuple[str, str | None]] = []

    def handle_structural(ctx: _TaskRuntimeContextStub, task) -> None:
        seen.append((task.id, ctx.workspace_id))

    task = queue.enqueue(
        "structural-task",
        available_at=0.0,
        task_id="structural-task",
    )
    worker = RuntimeTaskWorker(
        _TaskRuntimeContextStub(
            db_manager=postgres_manager,
            task_queue=queue,
            workspace_id="workspace-a",
        ),
        handlers={"structural-task": handle_structural},
        poll_interval_seconds=0.01,
    )

    await worker.start()
    for _ in range(100):
        if queue.get_task(task.id).status == "completed":
            break
        await asyncio.sleep(0.01)
    await worker.stop(0.05)

    completed = queue.get_task(task.id)
    assert completed.status == "completed"
    assert seen == [("structural-task", "workspace-a")]


@pytest.mark.asyncio
async def test_runtime_task_worker_start_is_idempotent_without_duplicate_execution(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    seen: list[str] = []

    def handle_task(ctx, task) -> None:
        del ctx
        seen.append(task.id)

    task = queue.enqueue("idempotent-task", available_at=0.0, task_id="idempotent-task")
    worker = RuntimeTaskWorker(
        ApplicationContext(db_manager=postgres_manager, task_queue=queue),
        handlers={"idempotent-task": handle_task},
        poll_interval_seconds=0.01,
    )

    await worker.start()
    runner = worker._runner
    reconciliation_runner = worker._reconciliation_runner
    await worker.start()
    await worker.start()

    assert worker._runner is runner
    assert worker._reconciliation_runner is reconciliation_runner
    try:
        for _ in range(100):
            if queue.get_task(task.id).status == "completed":
                break
            await asyncio.sleep(0.01)
    finally:
        await worker.stop(0.05)

    assert seen == [task.id]
    assert len(queue.list_task_runs(task_name="idempotent-task")) == 1


@pytest.mark.asyncio
async def test_runtime_task_worker_keeps_long_running_handler_fresh_without_subprocess(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue(
        "slow-runtime-task",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="slow-runtime-task",
    )
    claimed = queue.claim_next(now=1.0, workspace_id="workspace-a")
    assert claimed is not None

    async def slow_handler(context, queued_task):
        del context, queued_task
        await asyncio.sleep(0.5)

    worker = RuntimeTaskWorker(
        ctx,
        handlers={"slow-runtime-task": slow_handler},
        abandoned_recovery_interval_seconds=0.02,
        abandoned_task_stale_after_seconds=0.2,
    )

    await worker._process_task_with_reconciliation(claimed)

    completed = queue.get_task(task.id)
    assert completed.status == "completed"
    assert completed.subprocess_pid is None
    assert completed.last_error is None


@pytest.mark.asyncio
async def test_runtime_task_worker_excludes_owned_task_during_event_loop_starvation(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue(
        "starved-runtime-task",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="starved-runtime-task",
    )
    claimed = queue.claim_next(now=1.0, workspace_id="workspace-a")
    assert claimed is not None

    recovery_finished = threading.Event()
    recovery_results: list[object] = []
    recovery_errors: list[BaseException] = []

    def run_recovery() -> None:
        try:
            recovery_results.append(worker._recover_running_tasks(100.0))
        except BaseException as exc:
            recovery_errors.append(exc)
        finally:
            recovery_finished.set()

    async def starved_handler(context, queued_task):
        del context, queued_task
        threading.Thread(target=run_recovery).start()
        while not recovery_finished.is_set():
            time.sleep(0.01)

    worker = RuntimeTaskWorker(
        ctx,
        handlers={"starved-runtime-task": starved_handler},
        abandoned_task_stale_after_seconds=10.0,
    )

    await worker._process_task_with_reconciliation(claimed)

    if recovery_errors:
        raise recovery_errors[0]
    assert recovery_results == [[]]
    assert queue.get_task(task.id).status == "completed"


@pytest.mark.asyncio
async def test_runtime_task_worker_cleans_up_owned_task_after_processing(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue("owned-runtime-task", available_at=0.0, task_id="owned-runtime-task")
    claimed = queue.claim_next(now=1.0)
    assert claimed is not None
    ownership_seen: list[bool] = []

    async def handler(context, queued_task):
        del context, queued_task
        ownership_seen.append((task.id, claimed.execution_epoch) in worker._owned_task_attempts)

    worker = RuntimeTaskWorker(ctx, handlers={"owned-runtime-task": handler})

    await worker._process_task_with_reconciliation(claimed)

    assert ownership_seen == [True]
    assert worker._owned_task_attempts == set()


@pytest.mark.asyncio
async def test_runtime_task_worker_completes_claimed_tasks(postgres_manager: PostgresConnectionManager) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    seen_payloads: list[dict[str, str]] = []

    def handle_ingest(ctx: ApplicationContext, task) -> None:
        seen_payloads.append(task.data)

    ctx = ApplicationContext(db_manager=postgres_manager, task_queue=queue)
    task = queue.enqueue(
        "ingest-system1",
        data={"memory_id": "123"},
        available_at=0.0,
        task_id="ingest-system1",
    )
    worker = RuntimeTaskWorker(
        ctx,
        handlers={"ingest-system1": handle_ingest},
        poll_interval_seconds=0.01,
    )

    await worker.start()
    for _ in range(100):
        if queue.get_task(task.id).status == "completed":
            break
        await asyncio.sleep(0.01)
    await worker.stop(0.05)

    completed = queue.get_task(task.id)
    assert completed.status == "completed"
    assert seen_payloads == [{"memory_id": "123"}]
    task_runs = queue.list_task_runs(task_name="ingest-system1")
    assert len(task_runs) == 1
    assert task_runs[0].status == "completed"


