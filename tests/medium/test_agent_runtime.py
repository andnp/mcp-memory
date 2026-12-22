import asyncio
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pytest

import mcp_memory.core.agent_runtime as _agent_runtime_module
from mcp_memory.config import PostgresStorageConfig
from mcp_memory.context import ApplicationContext
from mcp_memory.core.agent_runtime import (
    AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS,
    CURATOR_TASK_NAME,
    SWEEPER_TASK_NAME,
    SYSTEM1_INGEST_TASK_NAME,
    _provider_for_task,
    bootstrap_background_tasks,
    build_runtime_task_worker,
    handle_ingest_system1_task,
    handle_sweeper_task,
)
from mcp_memory.core.maintenance_schedule import RECURRING_TASK_INTERVAL_SECONDS
from mcp_memory.core.ports.work_items import EXECUTION_LANE_AGENTIC, WORK_FAMILY_MEMORY_CURATION_REVIEW
from mcp_memory.core.task_handlers import SYSTEM1_INGEST_PRIORITY
from mcp_memory.core.task_handlers.curator_support import (
    CURATOR_MAX_MEMORY_CHARS,
    CURATOR_MAX_SEED_RECORDS,
)
from mcp_memory.core.task_handlers.curator_support import (
    select_curator_seed_records as _select_curator_seed_records,
)
from mcp_memory.core.task_handlers.ingest import (
    SEMANTIC_SEEDED_GROUPING_STRATEGY,
    build_ingest_groups,
)
from mcp_memory.core.task_worker import RuntimeTaskWorker
from mcp_memory.core.tasks import (
    TaskRecord,
)
from mcp_memory.mcp.runtime import create_runtime
from mcp_memory.relational.search import RelationalMemorySearchService
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_journal import PostgresSystem1Journal
from mcp_memory.storage.postgres_provider_usage_store import PostgresProviderUsageRepository
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue
from tests.sdk.providers import FakeAIProvider
from tests.support.postgres_queries import execute_postgres, query_postgres

pytestmark = pytest.mark.medium


PROJECT_MANAGER_TASK_NAME = "project-manager"
FACT_CHECKER_TASK_NAME = "fact-checker"
DEDUPLICATOR_TASK_NAME = "deduplicator"
REMOVED_CONFLICT_SCREENING_TASK_NAME = "conflict-screening"
REMOVED_DEDUP_PREP_TASK_NAME = "dedup-prep"
REMOVED_TAG_NORMALIZER_TASK_NAME = "tag-normalizer"
REMOVED_GRAPH_LINK_DISCOVERY_TASK_NAME = "graph-link-discovery"
REMOVED_MAINTENANCE_TASK_NAMES = (
    REMOVED_CONFLICT_SCREENING_TASK_NAME,
    REMOVED_DEDUP_PREP_TASK_NAME,
    REMOVED_TAG_NORMALIZER_TASK_NAME,
)
UNSUPPORTED_RUNTIME_MAINTENANCE_TASK_NAMES = (
    *REMOVED_MAINTENANCE_TASK_NAMES,
    REMOVED_GRAPH_LINK_DISCOVERY_TASK_NAME,
)


class _BootstrapContextStub:
    def __init__(self, *, task_queue, config=None, journal=None) -> None:
        self.task_queue = task_queue
        self.config = config
        self.journal = journal


class _ProviderSelectionContextStub:
    def __init__(self, *, config=None, ai_provider_registry=None, provider_policy_events=None) -> None:
        self.config = config
        self.ai_provider_registry = ai_provider_registry
        self.provider_policy_events = provider_policy_events


@pytest.fixture
def db_manager(postgres_storage_config: PostgresStorageConfig) -> Generator[PostgresConnectionManager]:
    with PostgresConnectionManager(postgres_storage_config) as manager:
        yield manager


@pytest.mark.asyncio
async def test_ingest_handler_leaves_thoughts_pending_without_provider(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.journal is not None
    assert runtime.task_queue is not None
    assert runtime.repository is not None

    try:
        runtime.journal.record("track sqlite queue status updates")
        runtime.journal.record("track sqlite queue worker retries")
        task = runtime.task_queue.enqueue(
            SYSTEM1_INGEST_TASK_NAME,
            workspace_id=runtime.workspace_id,
            data={"workspace_id": runtime.workspace_id},
            available_at=0.0,
            task_id="ingest-test",
        )

        result = await handle_ingest_system1_task(runtime, task)
        records = runtime.repository.list_memories(workspace_id=runtime.workspace_id)

        assert result["reason"] == "no_provider"
        assert result["created_memory_ids"] == []
        assert result["recoverable_entry_ids"] == []
        assert records == []
        assert runtime.journal.count_by_status() == {"pending": 2}
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_ingest_handler_skips_provider_when_no_pending_entries(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.journal is not None
    assert runtime.task_queue is not None

    try:
        task = runtime.task_queue.enqueue(
            SYSTEM1_INGEST_TASK_NAME,
            workspace_id=runtime.workspace_id,
            data={"workspace_id": runtime.workspace_id},
            available_at=0.0,
            task_id="ingest-no-pending",
        )

        provider = FakeAIProvider(responses=[{"summary": "should not be used"}])
        result = await handle_ingest_system1_task(runtime, task, provider)

        assert result["created_memory_ids"] == []
        assert result["claimed_entry_ids"] == []
        assert result["reason"] == "no_pending_entries"
        assert provider.call_count == 0
    finally:
        runtime.close()


def test_bootstrap_background_tasks_is_idempotent(db_manager) -> None:
    queue = PostgresTaskQueue(db_manager)
    from mcp_memory.context import ApplicationContext

    ctx = ApplicationContext(workspace_id="workspace-a", db_manager=db_manager, task_queue=queue)

    bootstrap_background_tasks(ctx)
    bootstrap_background_tasks(ctx)

    assert queue.count_by_status() == {"pending": 2}
    assert queue.find_open_task(PROJECT_MANAGER_TASK_NAME, None) is None
    assert queue.find_open_task(FACT_CHECKER_TASK_NAME, None) is None
    assert queue.find_open_task(REMOVED_GRAPH_LINK_DISCOVERY_TASK_NAME, None) is None
    assert queue.find_open_task(DEDUPLICATOR_TASK_NAME, None) is None
    assert queue.find_open_task(SWEEPER_TASK_NAME, None) is not None
    assert queue.find_open_task(CURATOR_TASK_NAME, None) is not None
    project_manager_task = queue.find_open_task(PROJECT_MANAGER_TASK_NAME, None)
    deduplicator_task = queue.find_open_task(DEDUPLICATOR_TASK_NAME, None)
    assert project_manager_task is None
    assert deduplicator_task is None
    curator_task = queue.find_open_task(CURATOR_TASK_NAME, None)
    assert curator_task is not None
    assert curator_task.data["interval_seconds"] == RECURRING_TASK_INTERVAL_SECONDS[CURATOR_TASK_NAME]
    assert RECURRING_TASK_INTERVAL_SECONDS[CURATOR_TASK_NAME] == 1800.0
def test_bootstrap_background_tasks_accepts_bootstrap_capability_view(db_manager) -> None:
    queue = PostgresTaskQueue(db_manager)

    bootstrap_background_tasks(_BootstrapContextStub(task_queue=queue))

    assert queue.count_by_status() == {"pending": 2}
    assert queue.find_open_task(PROJECT_MANAGER_TASK_NAME, None) is None
    assert queue.find_open_task(DEDUPLICATOR_TASK_NAME, None) is None
def test_retired_cleanup_agents_are_absent_from_recurring_schedule() -> None:
    for retired_task_name in (PROJECT_MANAGER_TASK_NAME, FACT_CHECKER_TASK_NAME, DEDUPLICATOR_TASK_NAME):
        assert retired_task_name not in RECURRING_TASK_INTERVAL_SECONDS
        assert retired_task_name not in AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS
    assert SWEEPER_TASK_NAME in AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS
    assert CURATOR_TASK_NAME in AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS


def test_autonomous_recurring_schedule_excludes_weak_frontier_and_screening_tasks() -> None:
    assert REMOVED_GRAPH_LINK_DISCOVERY_TASK_NAME not in AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS
    assert REMOVED_CONFLICT_SCREENING_TASK_NAME not in AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS
    assert REMOVED_DEDUP_PREP_TASK_NAME not in AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS
    assert REMOVED_TAG_NORMALIZER_TASK_NAME not in AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS
    assert REMOVED_GRAPH_LINK_DISCOVERY_TASK_NAME not in RECURRING_TASK_INTERVAL_SECONDS
    assert REMOVED_CONFLICT_SCREENING_TASK_NAME not in RECURRING_TASK_INTERVAL_SECONDS
    assert REMOVED_DEDUP_PREP_TASK_NAME not in RECURRING_TASK_INTERVAL_SECONDS
    assert REMOVED_TAG_NORMALIZER_TASK_NAME not in RECURRING_TASK_INTERVAL_SECONDS


@pytest.mark.asyncio
@pytest.mark.parametrize("unsupported_task_name", UNSUPPORTED_RUNTIME_MAINTENANCE_TASK_NAMES)
async def test_runtime_task_worker_fails_unsupported_manual_maintenance_rows_without_registered_handler(
    db_manager,
    unsupported_task_name: str,
) -> None:
    queue = PostgresTaskQueue(db_manager)
    ctx = ApplicationContext(db_manager=db_manager, task_queue=queue)

    task = queue.enqueue(
        unsupported_task_name,
        workspace_id=None,
        data={"workspace_id": None},
        available_at=0.0,
        task_id=f"legacy:{unsupported_task_name}",
    )
    claimed = queue.claim_next(now=100.0)
    assert claimed is not None

    worker = build_runtime_task_worker(ctx)

    assert unsupported_task_name not in worker._handlers

    await worker._process_task(claimed)

    failed = queue.get_task(task.id)
    assert failed.status == "failed"
    assert failed.last_error == f"No task handler registered for {unsupported_task_name}"


def test_build_runtime_task_worker_does_not_register_unsupported_removed_task_names(db_manager) -> None:
    ctx = ApplicationContext(db_manager=db_manager, task_queue=PostgresTaskQueue(db_manager))

    worker = build_runtime_task_worker(ctx)

    for unsupported_task_name in UNSUPPORTED_RUNTIME_MAINTENANCE_TASK_NAMES:
        assert unsupported_task_name not in worker._handlers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task_name", "handler_name", "expect_direct_provider"),
    [
        (CURATOR_TASK_NAME, "handle_memory_curator_task", True),
    ],
)
async def test_runtime_task_worker_provider_routing_keeps_structural_seeders_providerless(
    monkeypatch,
    db_manager,
    task_name: str,
    handler_name: str,
    expect_direct_provider: bool,
) -> None:
    queue = PostgresTaskQueue(db_manager)
    ctx = ApplicationContext(db_manager=db_manager, task_queue=queue)
    task = queue.enqueue(
        task_name,
        workspace_id=None,
        data={},
        available_at=0.0,
        task_id=f"provider-routing:{task_name}",
    )
    direct_provider = object()
    captured: dict[str, object | None] = {"provider": None}

    async def _stub_handler(stub_ctx, stub_task, provider=None):
        assert stub_ctx is ctx
        assert stub_task.id == task.id
        captured["provider"] = provider
        return {"status": "ok"}

    monkeypatch.setattr(_agent_runtime_module, handler_name, _stub_handler)

    worker = build_runtime_task_worker(ctx, provider=direct_provider)

    result = await worker._handlers[task_name](ctx, task)

    assert result == {"status": "ok"}
    if expect_direct_provider:
        assert captured["provider"] is direct_provider
    else:
        assert captured["provider"] is None


def test_provider_for_task_accepts_provider_selection_capability_view() -> None:
    class _AgenticProvider:
        def __init__(self) -> None:
            self.bound_contexts: list[dict[str, object | None]] = []

        def with_usage_context(
            self,
            *,
            task_name: str | None,
            task_id: str | None = None,
            execution_epoch: int | None = None,
            workspace_id: str | None = None,
        ) -> dict[str, object | None]:
            bound: dict[str, object | None] = {
                "task_name": task_name,
                "task_id": task_id,
                "execution_epoch": execution_epoch,
                "workspace_id": workspace_id,
            }
            self.bound_contexts.append(bound)
            return bound

    provider = _AgenticProvider()
    task = TaskRecord(
        id="provider-selection-capability-view",
        task_name=CURATOR_TASK_NAME,
        data={"workspace_id": "workspace-a"},
        workspace_id="workspace-a",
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

    selected = _provider_for_task(
        _ProviderSelectionContextStub(),
        None,
        provider,
        CURATOR_TASK_NAME,
        task,
    )

    assert selected == {
        "task_name": CURATOR_TASK_NAME,
        "task_id": task.id,
        "execution_epoch": task.execution_epoch,
        "workspace_id": task.workspace_id,
    }
    assert provider.bound_contexts == [selected]


def test_bootstrap_background_tasks_enqueues_ingest_when_pending_thoughts_exist(db_manager) -> None:
    queue = PostgresTaskQueue(db_manager)
    from mcp_memory.context import ApplicationContext

    journal = PostgresSystem1Journal(db_manager)
    journal.record("capture pending context", workspace_id="workspace-a")
    ctx = ApplicationContext(
        workspace_id="workspace-a",
        db_manager=db_manager,
        task_queue=queue,
        journal=journal,
    )

    bootstrap_background_tasks(ctx)

    ingest_task = queue.find_open_task(SYSTEM1_INGEST_TASK_NAME, None)
    assert ingest_task is not None
    assert ingest_task.data["trigger"] == "system1_debounce"
    assert ingest_task.available_at > ingest_task.created_at
    assert ingest_task.priority == SYSTEM1_INGEST_PRIORITY


def test_bootstrap_background_tasks_pulls_ingest_forward_at_threshold(db_manager) -> None:
    queue = PostgresTaskQueue(db_manager)
    from mcp_memory.context import ApplicationContext

    journal = PostgresSystem1Journal(db_manager)
    for index in range(40):
        journal.record(f"capture pending context {index}", workspace_id="workspace-a")
    ctx = ApplicationContext(
        workspace_id="workspace-a",
        db_manager=db_manager,
        task_queue=queue,
        journal=journal,
    )

    bootstrap_background_tasks(ctx)

    ingest_task = queue.find_open_task(SYSTEM1_INGEST_TASK_NAME, None)
    assert ingest_task is not None
    assert ingest_task.data["trigger"] == "system1_threshold"
    assert ingest_task.available_at <= ingest_task.updated_at
    assert ingest_task.priority == SYSTEM1_INGEST_PRIORITY


def test_bootstrap_background_tasks_respects_persistent_task_cadence(monkeypatch, db_manager) -> None:
    queue = PostgresTaskQueue(db_manager)
    from mcp_memory.context import ApplicationContext

    monkeypatch.setattr("mcp_memory.core.maintenance_idle.time.time", lambda: 200.0)
    monkeypatch.setattr("mcp_memory.core.maintenance_idle.compute_recurring_jitter_seconds", lambda interval_seconds: 0.0)

    task = queue.enqueue(
        SWEEPER_TASK_NAME,
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="sweeper-seed",
    )
    claimed = queue.claim_next(now=100.0)
    assert claimed is not None
    queue.complete(task.id, completed_at=120.0, run_result={"updated": 1})

    ctx = ApplicationContext(workspace_id="workspace-a", db_manager=db_manager, task_queue=queue)
    bootstrap_background_tasks(ctx)

    scheduled = queue.find_open_task(SWEEPER_TASK_NAME, None)
    assert scheduled is not None
    assert scheduled.available_at == pytest.approx(120.0 + RECURRING_TASK_INTERVAL_SECONDS[SWEEPER_TASK_NAME])


def test_bootstrap_background_tasks_uses_thirty_minute_curator_cadence(monkeypatch, db_manager) -> None:
    queue = PostgresTaskQueue(db_manager)
    from mcp_memory.context import ApplicationContext

    monkeypatch.setattr("mcp_memory.core.maintenance_idle.time.time", lambda: 20000.0)
    monkeypatch.setattr("mcp_memory.core.maintenance_idle.compute_recurring_jitter_seconds", lambda interval_seconds: 0.0)

    task = queue.enqueue(
        CURATOR_TASK_NAME,
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="curator-seed",
    )
    claimed = queue.claim_next(now=100.0)
    assert claimed is not None
    queue.complete(task.id, completed_at=1200.0, run_result={"mutations": 1})

    ctx = ApplicationContext(workspace_id="workspace-a", db_manager=db_manager, task_queue=queue)
    bootstrap_background_tasks(ctx)

    scheduled = queue.find_open_task(CURATOR_TASK_NAME, None)
    assert scheduled is not None
    assert scheduled.available_at == pytest.approx(max(1200.0 + RECURRING_TASK_INTERVAL_SECONDS[CURATOR_TASK_NAME], 20000.0))
    assert scheduled.data["interval_seconds"] == 1800.0


def test_bootstrap_background_tasks_refreshes_stale_interval_without_moving_due_time(monkeypatch, db_manager) -> None:
    queue = PostgresTaskQueue(db_manager)
    from mcp_memory.context import ApplicationContext

    monkeypatch.setattr("mcp_memory.core.maintenance_idle.time.time", lambda: 1500.0)
    monkeypatch.setattr("mcp_memory.core.maintenance_idle.compute_recurring_jitter_seconds", lambda interval_seconds: 0.0)

    completed = queue.enqueue(
        CURATOR_TASK_NAME,
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="curator-completed-seed",
    )
    claimed = queue.claim_next(now=100.0)
    assert claimed is not None
    queue.complete(completed.id, completed_at=1200.0, run_result={"mutations": 1})

    stale = queue.enqueue(
        CURATOR_TASK_NAME,
        workspace_id=None,
        available_at=22800.0,
        data={
            "workspace_id": None,
            "trigger": "recurring_follow_up",
            "interval_seconds": 21600.0,
        },
        task_id="curator-stale-recurring",
    )

    ctx = ApplicationContext(workspace_id="workspace-a", db_manager=db_manager, task_queue=queue)
    bootstrap_background_tasks(ctx)

    refreshed = queue.get_task(stale.id)
    assert refreshed.status == "pending"
    assert refreshed.data["interval_seconds"] == RECURRING_TASK_INTERVAL_SECONDS[CURATOR_TASK_NAME]
    assert refreshed.available_at == pytest.approx(22800.0)


def test_bootstrap_background_tasks_applies_jitter_to_new_recurring_tasks(monkeypatch, db_manager) -> None:
    queue = PostgresTaskQueue(db_manager)
    from mcp_memory.context import ApplicationContext

    monkeypatch.setattr("mcp_memory.core.maintenance_idle.time.time", lambda: 200.0)
    monkeypatch.setattr("mcp_memory.core.maintenance_idle.compute_recurring_jitter_seconds", lambda interval_seconds: 30.0)

    ctx = ApplicationContext(workspace_id="workspace-a", db_manager=db_manager, task_queue=queue)
    bootstrap_background_tasks(ctx)

    scheduled = queue.find_open_task(SWEEPER_TASK_NAME, None)
    assert scheduled is not None
    assert scheduled.available_at == pytest.approx(230.0)
    assert scheduled.data["trigger"] == "recurring_schedule"
    assert scheduled.data["jitter_seconds"] == pytest.approx(30.0)


def test_bootstrap_background_tasks_preserves_idle_paused_recurring_maintenance(monkeypatch, db_manager) -> None:
    queue = PostgresTaskQueue(db_manager)
    from mcp_memory.context import ApplicationContext

    journal = PostgresSystem1Journal(db_manager)
    monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda: 100.0)
    journal.record("old thought", workspace_id="workspace-a")

    paused = queue.enqueue(
        CURATOR_TASK_NAME,
        workspace_id=None,
        available_at=0.0,
        data={
            "workspace_id": None,
            "trigger": "recurring_follow_up",
            "interval_seconds": RECURRING_TASK_INTERVAL_SECONDS[CURATOR_TASK_NAME],
        },
        task_id="paused-curator-bootstrap",
    )
    assert queue.claim_next(now=200.0) is not None
    queue.complete(
        paused.id,
        completed_at=201.0,
        run_result={
            "paused_for_idle": True,
            "idle_seconds": 4000.0,
            "last_thought_at": 100.0,
        },
    )

    monkeypatch.setattr("mcp_memory.core.maintenance_idle.time.time", lambda: 5000.0)
    monkeypatch.setattr("mcp_memory.core.maintenance_idle.compute_recurring_jitter_seconds", lambda interval_seconds: 0.0)

    ctx = ApplicationContext(workspace_id="workspace-a", db_manager=db_manager, task_queue=queue, journal=journal)

    bootstrap_background_tasks(ctx)

    assert queue.find_open_task(CURATOR_TASK_NAME, None) is None
def test_sweeper_preserves_unexpired_recoverable_entries_and_is_idempotent(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=str(workspace), cwd=workspace)
    assert runtime.db_manager is not None
    assert runtime.journal is not None

    class _VectorStoreSpy:
        def __init__(self) -> None:
            self.deleted: list[tuple[str, str, str | None]] = []

        def delete(self, *, source_kind: str, source_id: str, model_name: str | None) -> None:
            self.deleted.append((source_kind, source_id, model_name))

    runtime.vector_store = _VectorStoreSpy()
    runtime.embedder = None

    try:
        cutoff_timestamp = (datetime.now(UTC) - timedelta(days=8)).timestamp()
        future_recoverable_until = (datetime.now(UTC) + timedelta(days=1)).timestamp()
        execute_postgres(
            runtime.db_manager,
            "INSERT INTO tasks (id, task_name, workspace_id, data, status, priority, retries_count, max_retries, created_at, updated_at, available_at, completed_at, last_error) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                "old-sweeper-completed-task",
                "sweeper",
                runtime.workspace_id,
                "{}",
                "completed",
                100,
                0,
                3,
                cutoff_timestamp,
                cutoff_timestamp,
                cutoff_timestamp,
                cutoff_timestamp,
                None,
            ),
        )
        execute_postgres(
            runtime.db_manager,
            "INSERT INTO system1_journal (content, workspace_id, timestamp, status) VALUES (%s, %s, %s, %s)",
            ("processed note", runtime.workspace_id, cutoff_timestamp, "processed"),
        )
        expired_id = query_postgres(
            runtime.db_manager,
            "INSERT INTO system1_journal (content, workspace_id, timestamp, status, recoverable_until) VALUES (%s, %s, %s, %s, %s) RETURNING id",
            ("expired recoverable note", runtime.workspace_id, cutoff_timestamp, "recoverable", cutoff_timestamp),
        )[0][0]
        preserved_id = query_postgres(
            runtime.db_manager,
            "INSERT INTO system1_journal (content, workspace_id, timestamp, status, recoverable_until) VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (
                "still recoverable note",
                runtime.workspace_id,
                cutoff_timestamp,
                "recoverable",
                future_recoverable_until,
            ),
        )[0][0]

        task = TaskRecord(
            id="sweeper-idempotence-task",
            task_name=SWEEPER_TASK_NAME,
            data={"workspace_id": runtime.workspace_id},
            workspace_id=runtime.workspace_id,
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

        first = handle_sweeper_task(runtime, task)
        second = handle_sweeper_task(runtime, task)

        remaining_recoverable = query_postgres(
            runtime.db_manager,
            "SELECT id FROM system1_journal WHERE status = 'recoverable' ORDER BY id ASC",
        )

        assert first["deleted_tasks"] == 1
        assert first["deleted_journal_entries"] == 2
        assert first["gc_metadata_records"] == 0
        assert first["lineage_hotspots"]["examples"] == []
        assert second["deleted_tasks"] == 0
        assert second["deleted_journal_entries"] == 0
        assert second["gc_metadata_records"] == 0
        assert second["lineage_hotspots"]["examples"] == []
        assert [row[0] for row in remaining_recoverable] == [preserved_id]
        assert runtime.journal.count_by_status() == {"recoverable": 1}
        assert runtime.vector_store.deleted == [("thought", str(expired_id), None)]
    finally:
        runtime.close()
@pytest.mark.asyncio
async def test_runtime_task_worker_periodically_recovers_dead_subprocess_tasks(db_manager, monkeypatch) -> None:
    queue = PostgresTaskQueue(db_manager)
    repository = PostgresProviderUsageRepository(db_manager, workspace_id="workspace-a")
    ctx = ApplicationContext(
        db_manager=db_manager,
        task_queue=queue,
        provider_usage=repository,
        workspace_id="workspace-a",
    )
    task = queue.enqueue(
        SYSTEM1_INGEST_TASK_NAME,
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="midrun-dead-provider-task",
    )
    assert queue.claim_next(now=1.0, workspace_id="workspace-a") is not None
    queue.set_running_process(task.id, subprocess_pid=9999, request_id="req-midrun-dead", updated_at=2.0)
    repository.record_conversation(
        request_id="req-midrun-dead",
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

    monkeypatch.setattr("mcp_memory.core.tasks._is_process_alive", lambda pid: False)
    worker = RuntimeTaskWorker(
        ctx,
        handlers={SYSTEM1_INGEST_TASK_NAME: lambda context, queued_task: None},
        poll_interval_seconds=0.01,
        abandoned_recovery_interval_seconds=0.01,
        abandoned_task_stale_after_seconds=0.0,
        retry_delay_seconds=45.0,
    )

    await worker.start()
    try:
        for _ in range(30):
            if queue.get_task(task.id).status == "pending":
                break
            await asyncio.sleep(0.01)
    finally:
        await worker.stop(0.05)

    retried = queue.get_task(task.id)
    conversation = repository.get_conversation("req-midrun-dead")[0]

    assert retried.status == "pending"
    assert retried.last_error == "Provider subprocess 9999 exited unexpectedly"
    assert retried.retries_count == 1
    assert retried.available_at == pytest.approx(retried.updated_at + 45.0)
    assert conversation.status == "error"
    assert conversation.error_text == "Provider subprocess 9999 exited unexpectedly"
    assert conversation.reason_category == "recovery"
    assert conversation.reason_code == "provider_subprocess_exited_retry"


@pytest.mark.asyncio
async def test_runtime_task_worker_recovers_genuinely_stale_task_on_startup(db_manager) -> None:
    queue = PostgresTaskQueue(db_manager)
    ctx = ApplicationContext(db_manager=db_manager, task_queue=queue, workspace_id="workspace-a")
    task = queue.enqueue(
        "stale-runtime-task",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="stale-runtime-task",
    )
    claimed = queue.claim_next(now=1.0, workspace_id="workspace-a")
    assert claimed is not None
    queue.touch_running_task(task.id, updated_at=1.0, execution_epoch=claimed.execution_epoch)

    worker = RuntimeTaskWorker(
        ctx,
        handlers={"stale-runtime-task": lambda context, queued_task: None},
        abandoned_task_stale_after_seconds=10.0,
    )

    assert worker._owned_task_attempts == set()
    await worker._run_reconciliation_pass(now=100.0, reason="startup")

    recovered = queue.get_task(task.id)
    assert recovered.status == "pending"
    assert recovered.last_error == "Task was abandoned without an active provider subprocess"


@pytest.mark.asyncio
async def test_runtime_task_worker_survives_unexpected_post_claim_errors(db_manager, monkeypatch) -> None:
    queue = PostgresTaskQueue(db_manager)
    ctx = ApplicationContext(db_manager=db_manager, task_queue=queue, workspace_id="workspace-a")
    first_task = queue.enqueue(
        "test-runtime-worker-resilience",
        workspace_id="workspace-a",
        max_retries=1,
        available_at=0.0,
        task_id="runtime-worker-resilience-1",
    )
    second_task = queue.enqueue(
        "test-runtime-worker-resilience",
        workspace_id="workspace-a",
        available_at=0.0,
        task_id="runtime-worker-resilience-2",
    )

    original_complete = queue.complete
    calls = 0

    def flaky_complete(task_id: str, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("synthetic completion failure")
        return original_complete(task_id, *args, **kwargs)

    monkeypatch.setattr(queue, "complete", flaky_complete)

    worker = RuntimeTaskWorker(
        ctx,
        handlers={"test-runtime-worker-resilience": lambda context, queued_task: {"task_id": queued_task.id}},
        poll_interval_seconds=0.01,
        abandoned_recovery_interval_seconds=60.0,
    )

    await worker.start()
    try:
        for _ in range(100):
            first = queue.get_task(first_task.id)
            second = queue.get_task(second_task.id)
            if first.status == "failed" and second.status == "completed":
                break
            await asyncio.sleep(0.01)
    finally:
        await worker.stop(0.05)

    refreshed_first = queue.get_task(first_task.id)
    refreshed_second = queue.get_task(second_task.id)

    assert refreshed_first.status == "failed"
    assert refreshed_first.last_error == "Unhandled runtime task worker error: synthetic completion failure"
    assert refreshed_second.status == "completed"


@pytest.mark.asyncio
async def test_runtime_task_worker_releases_claimed_work_items_when_task_fails(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.task_queue is not None
    assert runtime.work_items is not None

    try:
        work_item, created = runtime.work_items.enqueue_unique(
            family_key=WORK_FAMILY_MEMORY_CURATION_REVIEW,
            execution_lane=EXECUTION_LANE_AGENTIC,
            workspace_id=runtime.workspace_id,
            payload={"seed_memory_ids": ["seed-memory"], "workspace_id": runtime.workspace_id},
            priority=100,
            idempotency_key="test:runtime-worker-release-work-item",
        )
        assert created is True

        task = runtime.task_queue.enqueue(
            "test-work-item-release",
            workspace_id=runtime.workspace_id,
            available_at=0.0,
            task_id="test-work-item-release-task",
        )

        def failing_handler(context, queued_task):
            claimed = context.work_items.claim_batch(
                family_key=WORK_FAMILY_MEMORY_CURATION_REVIEW,
                execution_lane=EXECUTION_LANE_AGENTIC,
                lease_owner=queued_task.id,
                limit=1,
                workspace_id=queued_task.workspace_id,
            )
            assert len(claimed) == 1
            raise RuntimeError("synthetic handler crash")

        worker = RuntimeTaskWorker(
            runtime,
            handlers={"test-work-item-release": failing_handler},
            poll_interval_seconds=0.01,
            abandoned_recovery_interval_seconds=60.0,
        )

        await worker.start()
        try:
            for _ in range(100):
                refreshed_task = runtime.task_queue.get_task(task.id)
                refreshed_item = runtime.work_items.get_item(work_item.id)
                if refreshed_task.status == "failed" and refreshed_item.status == "pending":
                    break
                await asyncio.sleep(0.01)
        finally:
            await worker.stop(0.05)

        refreshed_task = runtime.task_queue.get_task(task.id)
        refreshed_item = runtime.work_items.get_item(work_item.id)

        assert refreshed_task.status == "failed"
        assert refreshed_task.last_error == "synthetic handler crash"
        assert refreshed_item.status == "pending"
        assert refreshed_item.lease_owner is None
        assert refreshed_item.attempt_count >= 1
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_runtime_task_worker_recovers_work_items_owned_by_terminal_tasks_on_startup(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.task_queue is not None
    assert runtime.work_items is not None

    try:
        task = runtime.task_queue.enqueue(
            "test-startup-work-item-recovery",
            workspace_id=runtime.workspace_id,
            available_at=0.0,
            task_id="test-startup-work-item-recovery-task",
        )
        claimed_task = runtime.task_queue.claim_next(now=1.0)
        assert claimed_task is not None

        work_item, created = runtime.work_items.enqueue_unique(
            family_key=WORK_FAMILY_MEMORY_CURATION_REVIEW,
            execution_lane=EXECUTION_LANE_AGENTIC,
            workspace_id=runtime.workspace_id,
            payload={"seed_memory_ids": ["seed-memory"], "workspace_id": runtime.workspace_id},
            priority=100,
            idempotency_key="test:runtime-worker-startup-recover-work-item",
        )
        assert created is True

        claimed_items = runtime.work_items.claim_batch(
            family_key=WORK_FAMILY_MEMORY_CURATION_REVIEW,
            execution_lane=EXECUTION_LANE_AGENTIC,
            lease_owner=task.id,
            limit=1,
            workspace_id=runtime.workspace_id,
        )
        assert len(claimed_items) == 1

        runtime.task_queue.fail_permanently(task.id, "synthetic terminal task")

        worker = RuntimeTaskWorker(
            runtime,
            handlers={"test-startup-work-item-recovery": lambda context, queued_task: None},
            poll_interval_seconds=0.01,
            abandoned_recovery_interval_seconds=60.0,
        )

        await worker.start()
        try:
            for _ in range(100):
                refreshed_item = runtime.work_items.get_item(work_item.id)
                if refreshed_item.status == "pending":
                    break
                await asyncio.sleep(0.01)
        finally:
            await worker.stop(0.05)

        refreshed_item = runtime.work_items.get_item(work_item.id)
        assert refreshed_item.status == "pending"
        assert refreshed_item.lease_owner is None
    finally:
        runtime.close()


def _curator_task_for_tests(workspace_id: str | None, *, task_id: str = "memory-curator-seed-test") -> TaskRecord:
    return TaskRecord(
        id=task_id,
        task_name=CURATOR_TASK_NAME,
        data={"workspace_id": workspace_id, "strategy": "anomaly"},
        workspace_id=workspace_id,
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


def test_memory_curator_recent_records_are_seeded_when_available(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.repository is not None

    try:
        base_time = datetime(2026, 3, 1, tzinfo=UTC)
        for index in range(8):
            created = runtime.repository.create_memory(
                title=f"Older observation {index}",
                content="short observation",
                workspace_ids=[runtime.workspace_id or "global"],
                memory_type="observation",
                tags=["routine"],
                created_at=(base_time + timedelta(days=index)).isoformat(),
                updated_at=(base_time + timedelta(days=index)).isoformat(),
            )
            assert created is not None

        recent = runtime.repository.create_memory(
            title="Recent rollout concern",
            content="Short recent fact that should still get curator pressure.",
            workspace_ids=[runtime.workspace_id or "global"],
            memory_type="fact",
            tags=["recent"],
            created_at=(base_time + timedelta(days=40)).isoformat(),
            updated_at=(base_time + timedelta(days=41)).isoformat(),
        )
        assert recent is not None

        seed_records = _select_curator_seed_records(runtime, _curator_task_for_tests(runtime.workspace_id))

        assert len(seed_records) == min(9, CURATOR_MAX_SEED_RECORDS)
        assert recent.id in {record.id for record in seed_records}
    finally:
        runtime.close()


def test_memory_curator_recency_quota_is_capped(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.repository is not None

    try:
        base_time = datetime(2026, 2, 1, tzinfo=UTC)
        older_ids: list[str] = []
        recent_ids: list[str] = []
        for index in range(12):
            older = runtime.repository.create_memory(
                title=f"Older observation {index}",
                content="short observation",
                workspace_ids=[runtime.workspace_id or "global"],
                memory_type="observation",
                tags=["older"],
                created_at=(base_time + timedelta(days=index)).isoformat(),
                updated_at=(base_time + timedelta(days=index)).isoformat(),
            )
            assert older is not None
            older_ids.append(older.id)

        for index in range(5):
            recent = runtime.repository.create_memory(
                title=f"Recent fact {index}",
                content="short recent fact",
                workspace_ids=[runtime.workspace_id or "global"],
                memory_type="fact",
                tags=["recent"],
                created_at=(base_time + timedelta(days=50 + index)).isoformat(),
                updated_at=(base_time + timedelta(days=50 + index)).isoformat(),
            )
            assert recent is not None
            recent_ids.append(recent.id)

        seed_records = _select_curator_seed_records(runtime, _curator_task_for_tests(runtime.workspace_id))
        seeded_ids = {record.id for record in seed_records}

        assert len(seed_records) == len(older_ids) + len(recent_ids)
        assert len(seeded_ids.intersection(recent_ids)) == len(recent_ids)
        assert seeded_ids.issuperset(older_ids)
    finally:
        runtime.close()


def test_memory_curator_anomaly_seeds_survive_recency_bias(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.repository is not None

    try:
        base_time = datetime(2026, 1, 1, tzinfo=UTC)
        first_anomaly = runtime.repository.create_memory(
            title="Oversized fact one",
            content="A" * (CURATOR_MAX_MEMORY_CHARS + 100),
            workspace_ids=[runtime.workspace_id or "global"],
            memory_type="fact",
            tags=["oversized"],
            created_at=base_time.isoformat(),
            updated_at=base_time.isoformat(),
        )
        second_anomaly = runtime.repository.create_memory(
            title="Oversized fact two",
            content="B" * (CURATOR_MAX_MEMORY_CHARS + 200),
            workspace_ids=[runtime.workspace_id or "global"],
            memory_type="fact",
            tags=["oversized"],
            created_at=(base_time + timedelta(days=1)).isoformat(),
            updated_at=(base_time + timedelta(days=1)).isoformat(),
        )
        assert first_anomaly is not None and second_anomaly is not None

        for index in range(8):
            created = runtime.repository.create_memory(
                title=f"Recent note {index}",
                content="short recent note",
                workspace_ids=[runtime.workspace_id or "global"],
                memory_type="fact",
                tags=["recent"],
                created_at=(base_time + timedelta(days=30 + index)).isoformat(),
                updated_at=(base_time + timedelta(days=30 + index)).isoformat(),
            )
            assert created is not None

        seed_records = _select_curator_seed_records(runtime, _curator_task_for_tests(runtime.workspace_id))
        seeded_ids = {record.id for record in seed_records}

        assert len(seed_records) == min(10, CURATOR_MAX_SEED_RECORDS)
        assert first_anomaly.id in seeded_ids
        assert second_anomaly.id in seeded_ids
    finally:
        runtime.close()


def test_memory_curator_fill_still_includes_older_candidates_after_recency_quota(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.repository is not None

    try:
        base_time = datetime(2026, 2, 1, tzinfo=UTC)
        older_ids: list[str] = []
        for index in range(4):
            older = runtime.repository.create_memory(
                title=f"Older observation {index}",
                content="short observation",
                workspace_ids=[runtime.workspace_id or "global"],
                memory_type="observation",
                tags=["older"],
                created_at=(base_time + timedelta(days=index)).isoformat(),
                updated_at=(base_time + timedelta(days=index)).isoformat(),
            )
            assert older is not None
            older_ids.append(older.id)

        recent_ids: list[str] = []
        for index in range(6):
            recent = runtime.repository.create_memory(
                title=f"Recent fact {index}",
                content="short recent fact",
                workspace_ids=[runtime.workspace_id or "global"],
                memory_type="fact",
                tags=["recent"],
                created_at=(base_time + timedelta(days=40 + index)).isoformat(),
                updated_at=(base_time + timedelta(days=40 + index)).isoformat(),
            )
            assert recent is not None
            recent_ids.append(recent.id)

        seed_records = _select_curator_seed_records(runtime, _curator_task_for_tests(runtime.workspace_id))
        seeded_ids = {record.id for record in seed_records}

        assert len(seed_records) == min(10, CURATOR_MAX_SEED_RECORDS)
        assert len(seeded_ids.intersection(recent_ids)) == 6
        assert seeded_ids.issuperset(older_ids)
    finally:
        runtime.close()


def test_memory_curator_size_anomaly_pass_can_surface_largest_memory(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.repository is not None

    try:
        largest = runtime.repository.create_memory(
            title="Largest fact",
            content="L" * (CURATOR_MAX_MEMORY_CHARS - 100),
            workspace_ids=[runtime.workspace_id or "global"],
            memory_type="fact",
            tags=["largest"],
        )
        assert largest is not None
        for index in range(9):
            created = runtime.repository.create_memory(
                title=f"Observation {index}",
                content="short observation",
                workspace_ids=[runtime.workspace_id or "global"],
                memory_type="observation",
                tags=["routine"],
            )
            assert created is not None

        seed_records = _select_curator_seed_records(
            runtime,
            TaskRecord(
                id="aaa",
                task_name=CURATOR_TASK_NAME,
                data={"workspace_id": runtime.workspace_id, "strategy": "anomaly"},
                workspace_id=runtime.workspace_id,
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
            ),
        )

        assert len(seed_records) == min(10, CURATOR_MAX_SEED_RECORDS)
        assert largest.id in {record.id for record in seed_records}
    finally:
        runtime.close()


def test_memory_curator_retrieval_friction_candidates_are_seeded(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.repository is not None

    try:
        base_time = datetime(2026, 1, 1, tzinfo=UTC)
        for index in range(20):
            created = runtime.repository.create_memory(
                title=f"Routine observation {index}",
                content="Short routine maintenance note.",
                workspace_ids=[runtime.workspace_id or "global"],
                memory_type="observation",
                tags=["routine"],
                created_at=(base_time + timedelta(days=index)).isoformat(),
                updated_at=(base_time + timedelta(days=index)).isoformat(),
            )
            assert created is not None

        flagged = runtime.repository.create_memory(
            title="Maintenance handler slice",
            content="Tiny child note that needs a more self-contained rewrite.",
            workspace_ids=[runtime.workspace_id or "global"],
            memory_type="fact",
            summary="Covers maintenance cleanup follow-up.",
            metadata={"split_from_memory_id": "parent-memory"},
            tags=["maintenance"],
            created_at=(base_time - timedelta(days=30)).isoformat(),
            updated_at=(base_time - timedelta(days=29)).isoformat(),
        )
        assert flagged is not None
        flagged = runtime.repository.update_memory(
            flagged.id,
            last_surfaced_at=(base_time + timedelta(days=60)).isoformat(),
        )
        assert flagged is not None

        seed_records = _select_curator_seed_records(runtime, _curator_task_for_tests(runtime.workspace_id))

        assert flagged.id in {record.id for record in seed_records}
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_runtime_worker_leaves_thoughts_pending_without_provider(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.journal is not None
    assert runtime.task_queue is not None
    assert runtime.repository is not None

    try:
        runtime.journal.record("first queue thought")
        runtime.journal.record("second queue thought")
        runtime.task_queue.enqueue(
            SYSTEM1_INGEST_TASK_NAME,
            workspace_id=runtime.workspace_id,
            data={"workspace_id": runtime.workspace_id},
            available_at=0.0,
        )
        worker = build_runtime_task_worker(runtime)
        await worker.start()

        for _ in range(50):
            if runtime.task_queue.count_by_status().get("completed", 0) >= 1:
                break
            await asyncio.sleep(0.02)
        await worker.stop(0.1)

        assert runtime.repository.list_memories(workspace_id=runtime.workspace_id) == []
        assert runtime.journal.count_by_status() == {"pending": 2}
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_runtime_worker_uses_configured_provider_for_ingest(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.journal is not None
    assert runtime.task_queue is not None
    assert runtime.repository is not None

    try:
        entry = runtime.journal.record("provider-backed ingest thought", workspace_id=runtime.workspace_id)
        fake_provider = FakeAIProvider(
            responses=[
                {
                    "decisions": [
                        {
                            "action": "create",
                            "entry_ids": [entry.id],
                            "title": "Provider-backed ingest thought",
                            "summary": "The configured provider decided this.",
                            "content": "Provider-backed ingest content.",
                            "tags": ["ingest"],
                            "memory_type": "observation",
                        }
                    ]
                }
            ]
        )
        runtime.ai_json_provider = fake_provider
        task = runtime.task_queue.enqueue(
            SYSTEM1_INGEST_TASK_NAME,
            workspace_id=runtime.workspace_id,
            data={"workspace_id": runtime.workspace_id},
            available_at=0.0,
            task_id="provider-backed-ingest",
        )
        worker = build_runtime_task_worker(runtime)

        await worker.start()
        for _ in range(50):
            if runtime.task_queue.get_task(task.id).status == "completed":
                break
            await asyncio.sleep(0.02)
        await worker.stop(0.1)

        assert fake_provider.call_count >= 1
        assert fake_provider.prompts
        assert "provider-backed ingest thought" in fake_provider.prompts[0]
        records = runtime.repository.list_memories(workspace_id=runtime.workspace_id)
        assert records
        assert records[0].title == "Provider-backed ingest thought"
    finally:
        runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task_name",
    [SYSTEM1_INGEST_TASK_NAME, CURATOR_TASK_NAME],
)
async def test_runtime_does_not_construct_provider_registry_during_tests(
    monkeypatch,
    tmp_path: Path,
    task_name: str,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.task_queue is not None

    try:
        task = runtime.task_queue.enqueue(
            task_name,
            workspace_id=runtime.workspace_id,
            data={"workspace_id": runtime.workspace_id},
            available_at=0.0,
            task_id=f"copilot-agentic-route-{task_name}",
        )

        selected = _provider_for_task(
            runtime,
            runtime.ai_json_provider,
            runtime.ai_agent_provider,
            task_name,
            task,
        )

        assert runtime.ai_json_provider is None
        assert runtime.ai_agent_provider is None
        assert runtime.ai_provider_registry == {}
        assert selected is None
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_runtime_worker_keeps_backlog_pending_without_provider(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.journal is not None
    assert runtime.task_queue is not None

    try:
        for index in range(45):
            runtime.journal.record(f"sqlite queue batch item {index}")

        runtime.task_queue.enqueue(
            SYSTEM1_INGEST_TASK_NAME,
            workspace_id=runtime.workspace_id,
            data={"workspace_id": runtime.workspace_id},
            available_at=0.0,
            task_id="drain-ingest-test",
        )

        worker = build_runtime_task_worker(runtime)
        await worker.start()
        for _ in range(150):
            if runtime.task_queue.count_by_status().get("completed", 0) >= 1:
                break
            await asyncio.sleep(0.02)
        await worker.stop(0.1)

        assert runtime.journal.count_by_status() == {"pending": 45}
        assert runtime.task_queue.find_open_task(SYSTEM1_INGEST_TASK_NAME, runtime.workspace_id) is None
    finally:
        runtime.close()


class _SemanticFakeEmbedder:
    model_name = "semantic-fake"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            if any(token in lowered for token in ["jwt", "session", "auth", "cookie"]):
                vectors.append([1.0, 0.0])
            elif any(token in lowered for token in ["sqlite", "wal", "database"]):
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.2, 0.2])
        return vectors


@pytest.mark.asyncio
async def test_build_ingest_groups_clusters_semantically_related_thoughts(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.journal is not None
    assert runtime.task_queue is not None
    assert runtime.repository is not None
    assert runtime.db_manager is not None

    runtime.embedder = _SemanticFakeEmbedder()
    if runtime.relational_search is not None:
        search = cast(RelationalMemorySearchService, runtime.relational_search)
        search._embedder = runtime.embedder
        search._vector_store = runtime.vector_store

    try:
        first = runtime.journal.record("jwt refresh rollout")
        second = runtime.journal.record("session cookie migration")
        third = runtime.journal.record("sqlite wal tuning")
        runtime.task_queue.enqueue(
            SYSTEM1_INGEST_TASK_NAME,
            workspace_id=runtime.workspace_id,
            data={"workspace_id": runtime.workspace_id},
            available_at=0.0,
            task_id="semantic-ingest-test",
        )

        assert runtime.workspace_id is not None
        groups = build_ingest_groups(
            runtime,
            runtime.journal.get_pending(),
            runtime.workspace_id,
            task_id="semantic-ingest-test",
            grouping_strategy=SEMANTIC_SEEDED_GROUPING_STRATEGY,
        )

        grouped_ids = [{entry.id for entry in group} for group in groups]
        assert {first.id, second.id} in grouped_ids
        assert {third.id} in grouped_ids
    finally:
        runtime.close()
