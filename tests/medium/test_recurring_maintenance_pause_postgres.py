from __future__ import annotations

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.journal_operations import RecordThoughtOperation
from mcp_memory.core.maintenance_idle import (
    AUTONOMOUS_MAINTENANCE_IDLE_THRESHOLD_SECONDS,
    resume_paused_recurring_maintenance,
    should_pause_autonomous_recurring_maintenance,
)
from mcp_memory.core.task_handlers import (
    CURATOR_TASK_NAME,
    PROJECT_MANAGER_TASK_NAME,
    RECURRING_TASK_INTERVAL_SECONDS,
)
from mcp_memory.core.task_worker import RuntimeTaskWorker
from mcp_memory.core.tasks import TaskRecord
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_journal import PostgresSystem1Journal
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue

pytestmark = pytest.mark.medium


REMOVED_CONFLICT_SCREENING_TASK_NAME = "conflict-screening"


@pytest.mark.asyncio
async def test_runtime_task_worker_pauses_idle_autonomous_recurring_maintenance(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)
    seen: list[str] = []

    monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda: 100.0)
    journal.record("old maintenance anchor", workspace_id="workspace-a")

    task = queue.enqueue(
        CURATOR_TASK_NAME,
        workspace_id=None,
        data={
            "workspace_id": None,
            "trigger": "recurring_follow_up",
            "interval_seconds": RECURRING_TASK_INTERVAL_SECONDS[CURATOR_TASK_NAME],
        },
        available_at=0.0,
        task_id="idle-curator",
    )
    claimed = queue.claim_next(now=100.0 + AUTONOMOUS_MAINTENANCE_IDLE_THRESHOLD_SECONDS + 1.0)
    assert claimed is not None

    monkeypatch.setattr(
        "mcp_memory.core.maintenance_idle.time.time",
        lambda: 100.0 + AUTONOMOUS_MAINTENANCE_IDLE_THRESHOLD_SECONDS + 1.0,
    )
    worker = RuntimeTaskWorker(
        ApplicationContext(db_manager=postgres_manager, task_queue=queue, journal=journal),
        handlers={CURATOR_TASK_NAME: lambda ctx, task: seen.append(task.id)},
        poll_interval_seconds=0.01,
    )

    await worker._process_task(claimed)

    completed = queue.get_task(task.id)
    run = queue.list_task_runs(task_id=task.id)[0]

    assert completed.status == "completed"
    assert seen == []
    assert queue.find_open_task(CURATOR_TASK_NAME, None) is None
    assert run.result["paused_for_idle"] is True
    assert run.result["last_thought_at"] == pytest.approx(100.0)
    assert run.result["idle_seconds"] == pytest.approx(AUTONOMOUS_MAINTENANCE_IDLE_THRESHOLD_SECONDS + 1.0)


@pytest.mark.asyncio
async def test_runtime_task_worker_does_not_pause_manual_maintenance_runs_when_idle(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)
    seen: list[str] = []

    monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda: 100.0)
    journal.record("old maintenance anchor", workspace_id="workspace-a")

    task = queue.enqueue(
        CURATOR_TASK_NAME,
        workspace_id=None,
        data={"workspace_id": None},
        available_at=0.0,
        task_id="manual-curator",
    )
    claimed = queue.claim_next(now=100.0 + AUTONOMOUS_MAINTENANCE_IDLE_THRESHOLD_SECONDS + 1.0)
    assert claimed is not None

    monkeypatch.setattr(
        "mcp_memory.core.maintenance_idle.time.time",
        lambda: 100.0 + AUTONOMOUS_MAINTENANCE_IDLE_THRESHOLD_SECONDS + 1.0,
    )
    worker = RuntimeTaskWorker(
        ApplicationContext(db_manager=postgres_manager, task_queue=queue, journal=journal),
        handlers={CURATOR_TASK_NAME: lambda ctx, task: seen.append(task.id)},
        poll_interval_seconds=0.01,
    )

    await worker._process_task(claimed)

    completed = queue.get_task(task.id)
    run = queue.list_task_runs(task_id=task.id)[0]

    assert completed.status == "completed"
    assert seen == ["manual-curator"]
    assert run.result == {}


def test_record_thought_operation_resumes_paused_recurring_maintenance(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)
    monkeypatch.setattr(
        "mcp_memory.core.maintenance_idle.compute_recurring_jitter_seconds",
        lambda interval_seconds: 0.0,
    )

    paused = queue.enqueue(
        CURATOR_TASK_NAME,
        workspace_id=None,
        data={
            "workspace_id": None,
            "trigger": "recurring_follow_up",
            "interval_seconds": RECURRING_TASK_INTERVAL_SECONDS[CURATOR_TASK_NAME],
        },
        available_at=0.0,
        task_id="paused-curator",
    )
    assert queue.claim_next(now=10.0) is not None
    queue.complete(
        paused.id,
        completed_at=20.0,
        run_result={
            "paused_for_idle": True,
            "idle_seconds": AUTONOMOUS_MAINTENANCE_IDLE_THRESHOLD_SECONDS + 5.0,
            "last_thought_at": 5.0,
        },
    )

    monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda: 200.0)
    payload = RecordThoughtOperation(journal, queue, "workspace-a").execute("fresh thought")
    resumed = queue.find_open_task(CURATOR_TASK_NAME, None)

    assert resumed is not None
    assert resumed.status == "pending"
    assert resumed.available_at == pytest.approx(200.0)
    assert resumed.data["trigger"] == "recurring_resume"
    assert payload["resumed_maintenance_tasks"] == [
        {
            "id": resumed.id,
            "status": "pending",
            "task_name": CURATOR_TASK_NAME,
            "workspace_id": None,
        }
    ]


def test_resume_paused_recurring_maintenance_applies_jitter(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)

    paused = queue.enqueue(
        CURATOR_TASK_NAME,
        workspace_id=None,
        data={
            "workspace_id": None,
            "trigger": "recurring_follow_up",
            "interval_seconds": RECURRING_TASK_INTERVAL_SECONDS[CURATOR_TASK_NAME],
        },
        available_at=0.0,
        task_id="paused-curator-jitter",
    )
    assert queue.claim_next(now=10.0) is not None
    queue.complete(
        paused.id,
        completed_at=20.0,
        run_result={
            "paused_for_idle": True,
            "idle_seconds": AUTONOMOUS_MAINTENANCE_IDLE_THRESHOLD_SECONDS + 5.0,
            "last_thought_at": 5.0,
            "interval_seconds": RECURRING_TASK_INTERVAL_SECONDS[CURATOR_TASK_NAME],
        },
    )

    monkeypatch.setattr(
        "mcp_memory.core.maintenance_idle.compute_recurring_jitter_seconds",
        lambda interval_seconds: 12.0,
    )

    resumed = resume_paused_recurring_maintenance(queue, now=200.0)[0]

    assert resumed.available_at == pytest.approx(212.0)
    assert resumed.data["trigger"] == "recurring_resume"
    assert resumed.data["jitter_seconds"] == pytest.approx(12.0)


def test_resume_paused_recurring_maintenance_ignores_removed_autonomous_tasks(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)

    paused = queue.enqueue(
        REMOVED_CONFLICT_SCREENING_TASK_NAME,
        workspace_id=None,
        data={
            "workspace_id": None,
            "trigger": "recurring_follow_up",
            "interval_seconds": 900.0,
        },
        available_at=0.0,
        task_id="paused-conflict-screening",
    )
    assert queue.claim_next(now=10.0) is not None
    queue.complete(
        paused.id,
        completed_at=20.0,
        run_result={
            "paused_for_idle": True,
            "idle_seconds": AUTONOMOUS_MAINTENANCE_IDLE_THRESHOLD_SECONDS + 5.0,
            "last_thought_at": 5.0,
            "interval_seconds": 900.0,
        },
    )

    assert resume_paused_recurring_maintenance(queue, now=200.0) == []
    assert queue.find_open_task(REMOVED_CONFLICT_SCREENING_TASK_NAME, None) is None


def test_resume_paused_recurring_maintenance_ignores_legacy_cleanup_rows(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)

    paused = queue.enqueue(
        PROJECT_MANAGER_TASK_NAME,
        workspace_id=None,
        data={
            "workspace_id": None,
            "trigger": "recurring_follow_up",
            "interval_seconds": RECURRING_TASK_INTERVAL_SECONDS[PROJECT_MANAGER_TASK_NAME],
        },
        available_at=0.0,
        task_id="paused-project-manager",
    )
    assert queue.claim_next(now=10.0) is not None
    queue.complete(
        paused.id,
        completed_at=20.0,
        run_result={
            "paused_for_idle": True,
            "idle_seconds": AUTONOMOUS_MAINTENANCE_IDLE_THRESHOLD_SECONDS + 5.0,
            "last_thought_at": 5.0,
            "interval_seconds": RECURRING_TASK_INTERVAL_SECONDS[PROJECT_MANAGER_TASK_NAME],
        },
    )

    monkeypatch.setattr(
        "mcp_memory.core.maintenance_idle.compute_recurring_jitter_seconds",
        lambda interval_seconds: 12.0,
    )

    assert resume_paused_recurring_maintenance(queue, now=200.0) == []
    assert queue.get_task(paused.id).status == "completed"
    assert queue.find_open_task(PROJECT_MANAGER_TASK_NAME, None) is None


def test_removed_frontier_and_screening_tasks_no_longer_pause_as_autonomous_recurring(
    postgres_manager: PostgresConnectionManager,
) -> None:
    journal = PostgresSystem1Journal(postgres_manager)
    journal.record("old maintenance anchor", workspace_id="workspace-a")

    task = TaskRecord(
        id="conflict-screening-recurring",
        task_name=REMOVED_CONFLICT_SCREENING_TASK_NAME,
        data={"workspace_id": None, "trigger": "recurring_follow_up", "interval_seconds": 900.0},
        workspace_id=None,
        status="running",
        priority=100,
        retries_count=0,
        max_retries=3,
        created_at=0.0,
        updated_at=0.0,
        available_at=0.0,
        claimed_at=0.0,
        started_at=0.0,
        completed_at=None,
        last_error=None,
    )

    idle_state = should_pause_autonomous_recurring_maintenance(
        task,
        journal,
        now=100.0 + AUTONOMOUS_MAINTENANCE_IDLE_THRESHOLD_SECONDS + 1.0,
    )

    assert idle_state is None
