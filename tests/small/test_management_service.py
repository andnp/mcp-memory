import logging
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from mcp_memory.application.ports import MemorySearchPort
from mcp_memory.config import Config, StorageCacheMode
from mcp_memory.context import ApplicationContext
from mcp_memory.core.ports import (
    MemoryIDResolutionPort,
    ReadCacheValidationPort,
    SearchHealthPort,
    StartupHealthPort,
)
from mcp_memory.daemon_models import DaemonControllerView
from mcp_memory.daemon_ports import ManagementControllerPort
from mcp_memory.embeddings import EmbedderStatus
from mcp_memory.management.capabilities import ManagementCapabilities
from mcp_memory.management.health_reporting import build_embedding_status
from mcp_memory.management.models import ExecutionAttemptHealthPayload, NerdMetricsPayload
from mcp_memory.management.service import ManagementService
from mcp_memory.operational_store_rows import EmbeddingIntegrityEventSummary
from mcp_memory.relational.repository import RelationalMemoryRepository
from mcp_memory.storage.sqlite_task_queue import (
    SQLiteTaskQueue,
)
from mcp_memory.utils.sql_portable_runner import SQLiteManagementQueryAdapter

pytestmark = pytest.mark.small


@dataclass
class _ManagementContextStub:
    config: Config | None = None
    workspace_id: str | None = None
    workspace_root: Path | None = None
    memory_path: Path | None = None
    storage_backend: str | None = None
    db_manager: object = None
    journal: object = None
    repository: object = None
    relational_search: MemorySearchPort | None = None
    search_health: SearchHealthPort | None = None
    startup_health: StartupHealthPort | None = None
    read_cache_validation: ReadCacheValidationPort | None = None
    memory_id_resolution: MemoryIDResolutionPort | None = None
    read_cache: object = None
    task_queue: object = None
    ai_json_provider: object = None
    ai_agent_provider: object = None
    ai_provider_registry: dict[str, object] | None = None
    provider_usage: object = None
    runtime_logs: object = None
    retrieval_telemetry: object = None
    embedding_integrity_events: object = None
    embedder: object = None
    vector_store: object = None


def _build_management_service(
    db_manager,
    *,
    workspace_id: str | None,
    repository: RelationalMemoryRepository | None = None,
    task_queue: SQLiteTaskQueue | None = None,
) -> ManagementService:
    return ManagementService(
        ApplicationContext(
            workspace_id=workspace_id,
            memory_path=db_manager.db_path.parent,
            db_manager=db_manager,
            repository=repository,
            task_queue=task_queue,
            storage_backend="sqlite",
        ),
        cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)),
    )


def test_management_service_accepts_structural_management_context(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    service = ManagementService(
        _ManagementContextStub(
            workspace_id="workspace-a",
            memory_path=db_manager.db_path.parent,
            db_manager=db_manager,
            repository=repository,
            task_queue=task_queue,
        ),
        cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)),
    )

    health = service.get_health()

    assert health.storage_backend == "sqlite"
    assert service.workspace_id == "workspace-a"


def test_management_service_injects_storage_specific_nerd_metrics_adapter(db_manager, monkeypatch) -> None:
    service = _build_management_service(db_manager, workspace_id="workspace-a")
    seen: dict[str, object] = {}

    def capture_build_nerd_metrics(**kwargs):
        seen.update(kwargs)
        return NerdMetricsPayload(generated_at=0.0, window_hours=24, bucket_minutes=60)

    monkeypatch.setattr("mcp_memory.management.analytics_service.build_nerd_metrics", capture_build_nerd_metrics)

    service.get_nerd_metrics()

    assert isinstance(seen["query_adapter"], SQLiteManagementQueryAdapter)


def test_management_service_injects_storage_specific_task_reporting_adapter(db_manager) -> None:
    service = _build_management_service(db_manager, workspace_id="workspace-a")

    assert isinstance(service._task_reporting_service._dependencies.query_adapter, SQLiteManagementQueryAdapter)


def test_management_service_exposes_isolated_typed_capabilities(db_manager) -> None:
    service = _build_management_service(
        db_manager,
        workspace_id="workspace-a",
        repository=RelationalMemoryRepository(db_manager),
        task_queue=SQLiteTaskQueue(db_manager),
    )

    assert isinstance(service.capabilities, ManagementCapabilities)
    assert service.capabilities.reporting.health is service._runtime_health_service
    assert service.capabilities.reporting.analytics is service._analytics_service
    assert service.capabilities.maintenance.administration is service._task_administration_service
    assert service.capabilities.mutation.service is service._mutation_history_service
    assert service.capabilities.runtime.logs is service._runtime_log_service
    assert service.capabilities.memory.service is service._memory_service
    assert service.capabilities.reporting.get_health() == service.get_health()
    assert service.capabilities.maintenance.list_tasks() == service.list_tasks()
    assert service.capabilities.mutation.list_mutation_history().events == []
    assert service.capabilities.runtime.list_logs().logs == []
    assert service.capabilities.memory.list_memories().records == []


def test_management_service_omits_legacy_curation_mode_flags(db_manager) -> None:
    config = Config()
    service = ManagementService(
        ApplicationContext(
            config=config,
            memory_path=db_manager.db_path.parent,
            db_manager=db_manager,
            repository=RelationalMemoryRepository(db_manager),
            task_queue=SQLiteTaskQueue(db_manager),
        ),
        cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)),
    )

    health = service.get_health()
    metrics = service.get_nerd_metrics(window_hours=24, bucket_minutes=60, now=100.0)

    assert not hasattr(health, "shadow_mode_enabled")
    assert not hasattr(health, "normalize_execution_enabled")
    assert not hasattr(health, "create_link_execution_enabled")
    assert not hasattr(metrics.curation, "shadow_mode_enabled")
    assert not hasattr(metrics.curation, "normalize_execution_enabled")
    assert not hasattr(metrics.curation, "create_link_execution_enabled")


def test_management_service_health_tolerates_hook_client_count_failures(tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    class _BrokenHookService:
        def get_active_client_count(self) -> int:
            raise RuntimeError("hook_store_unavailable")

    service = ManagementService(
        _ManagementContextStub(workspace_id="workspace-a", memory_path=tmp_path),
        DaemonControllerView(hook_service=_BrokenHookService()),
    )

    with caplog.at_level(logging.WARNING):
        health = service.get_health()

    assert health.client_count == 0
    assert any("Failed to read active daemon client count" in message for message in caplog.messages)


def test_management_service_health_tolerates_transport_diagnostics_failures(
    tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    class _BrokenTransport:
        def get_diagnostics_snapshot(self) -> object:
            raise RuntimeError("transport_unavailable")

    service = ManagementService(
        _ManagementContextStub(memory_path=tmp_path),
        DaemonControllerView(transport_server=_BrokenTransport()),
    )

    with caplog.at_level(logging.WARNING):
        health = service.get_health()

    assert health.status == "ok"
    assert health.transport_diagnostics.current_in_flight_count == 0
    assert any("Failed to read daemon transport diagnostics" in message for message in caplog.messages)


def test_management_service_health_reports_storage_backend(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    service = ManagementService(
        ApplicationContext(
            workspace_id="workspace-a",
            memory_path=db_manager.db_path.parent,
            db_manager=db_manager,
            repository=repository,
            task_queue=task_queue,
            storage_backend="sqlite",
        ),
        cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)),
    )

    health = service.get_health()

    assert health.storage_backend == "sqlite"


def test_build_embedding_status_surfaces_blocked_fallback_persistence_policy_for_postgres() -> None:
    payload = build_embedding_status(
        SimpleNamespace(
            status=lambda: EmbedderStatus(
                model_name="hash:sentence-transformers/all-MiniLM-L6-v2",
                configured_model_name="sentence-transformers/all-MiniLM-L6-v2",
                backend="fallback",
                model_cached=False,
            )
        ),
        storage_backend="postgres",
        vector_store=SimpleNamespace(
            get_write_policy_state=lambda: SimpleNamespace(
                fallback_persistence_policy="blocked",
                blocked_fallback_write_count=2,
                last_blocked_fallback_model_name="hash:sentence-transformers/all-MiniLM-L6-v2",
            )
        ),
    )

    assert payload.model_name == "hash:sentence-transformers/all-MiniLM-L6-v2"
    assert payload.configured_model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert payload.backend == "fallback"
    assert payload.fallback_persistence_policy == "blocked"
    assert payload.blocked_fallback_write_count == 2
    assert payload.last_blocked_fallback_model_name == "hash:sentence-transformers/all-MiniLM-L6-v2"


def test_management_service_health_and_overview_surface_embedding_write_policy(tmp_path) -> None:
    fake_embedder = SimpleNamespace(
        status=lambda: EmbedderStatus(
            model_name="hash:sentence-transformers/all-MiniLM-L6-v2",
            configured_model_name="sentence-transformers/all-MiniLM-L6-v2",
            backend="fallback",
            model_cached=False,
        )
    )
    fake_vector_store = SimpleNamespace(
        get_write_policy_state=lambda: SimpleNamespace(
            fallback_persistence_policy="blocked",
            blocked_fallback_write_count=3,
            last_blocked_fallback_model_name="hash:sentence-transformers/all-MiniLM-L6-v2",
        )
    )
    service = ManagementService(
        ApplicationContext(
            workspace_id="workspace-a",
            memory_path=tmp_path,
            provider_usage=SimpleNamespace(
                summarize_usage=lambda workspace_id=None: [],
                list_conversations=lambda **kwargs: [],
            ),
            runtime_logs=SimpleNamespace(list_logs=lambda **kwargs: []),
            embedding_integrity_events=_NoEmbeddingIntegrityEvents(),
            embedder=fake_embedder,
            vector_store=fake_vector_store,
        ),
        cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)),
    )

    health = service.get_health()
    overview = service.get_overview()

    assert health.embeddings.configured_model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert health.embeddings.fallback_persistence_policy == "blocked"
    assert health.embeddings.blocked_fallback_write_count == 3
    assert health.embeddings.last_blocked_fallback_model_name == "hash:sentence-transformers/all-MiniLM-L6-v2"
    assert overview.embeddings.fallback_persistence_policy == "blocked"
    assert overview.embeddings.blocked_fallback_write_count == 3


class _NoEmbeddingIntegrityEvents:
    def summarize_events(self, *, workspace_id: str | None) -> EmbeddingIntegrityEventSummary:
        return EmbeddingIntegrityEventSummary()


@pytest.mark.parametrize(
    ("cache_enabled", "cache_mode", "read_cache_path", "expected_state", "expected_path_suffix"),
    [
        (False, "readonly", None, "disabled", None),
        (True, "writeback", None, "inactive", "cache/shared_read_cache.sqlite3"),
        (True, "writeback", "active-cache.sqlite3", "active", "active-cache.sqlite3"),
        (True, "readonly", None, "inactive", "cache/shared_read_cache.sqlite3"),
        (True, "readonly", "active-cache.sqlite3", "active", "active-cache.sqlite3"),
    ],
)
def test_management_service_health_reports_cache_state(
    tmp_path,
    cache_enabled: bool,
    cache_mode: StorageCacheMode,
    read_cache_path: str | None,
    expected_state: str,
    expected_path_suffix: str | None,
) -> None:
    """Health reports cache enablement, mode, activity state, and path for each configuration."""
    config = Config()
    config.storage.cache.enabled = cache_enabled
    config.storage.cache.mode = cache_mode
    read_cache = None if read_cache_path is None else SimpleNamespace(_db_path=tmp_path / read_cache_path)

    service = ManagementService(
        ApplicationContext(
            config=config,
            workspace_id="workspace-a",
            memory_path=tmp_path / "memories",
            embedding_integrity_events=_NoEmbeddingIntegrityEvents(),
            read_cache=read_cache,
        ),
        cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)),
    )

    health = service.get_health()

    assert health.cache.enabled is cache_enabled
    assert health.cache.mode == (cache_mode if cache_enabled else None)
    assert health.cache.state == expected_state
    if expected_path_suffix is None:
        assert health.cache.path is None
    else:
        assert health.cache.path is not None
        assert health.cache.path.endswith(expected_path_suffix)

def test_management_service_uses_postgres_runtime_log_repository_for_postgres_backend(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeRuntimeLogs:
        @property
        def retention_policy(self):
            return __import__("mcp_memory.config", fromlist=["LoggingConfig"]).LoggingConfig()

        def list_logs(self, **kwargs):
            captured["list_logs_kwargs"] = kwargs
            return []

        def summarize_logs(self, **kwargs):
            captured["summarize_logs_kwargs"] = kwargs
            return __import__("mcp_memory.runtime_log_store", fromlist=["RuntimeLogSummary"]).RuntimeLogSummary(total=0)

        def prune_logs(self, **kwargs):
            captured["prune_logs_kwargs"] = kwargs
            return 0

    monkeypatch.setattr(
        "mcp_memory.management.runtime_health_service.build_execution_attempt_health",
        lambda db_manager: ExecutionAttemptHealthPayload(),
    )

    db_manager = SimpleNamespace(db_path=None)
    service = ManagementService(
        ApplicationContext(
            workspace_id="workspace-a",
            db_manager=db_manager,
            storage_backend="postgres",
            embedding_integrity_events=_NoEmbeddingIntegrityEvents(),
            runtime_logs=FakeRuntimeLogs(),
            provider_usage=SimpleNamespace(list_conversations=lambda **kwargs: []),
        ),
        cast(ManagementControllerPort, SimpleNamespace(has_runtime=False, client_count=0)),
    )

    assert service.get_health().storage_backend == "postgres"
    assert service.list_logs().logs == []
    assert service.summarize_logs().total == 0
    assert service.prune_logs().deleted == 0
    assert captured["list_logs_kwargs"] == {
        "workspace_id": "workspace-a",
        "level": None,
        "logger_name": None,
        "source": None,
        "query": None,
        "after": None,
        "before": None,
        "limit": 50,
    }


def test_management_service_resolve_scoped_workspace_id_preserves_service_scoped_default_semantics(tmp_path) -> None:
    service = ManagementService(
        ApplicationContext(workspace_id="workspace-a", memory_path=tmp_path),
        cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)),
    )

    assert service._resolve_scoped_workspace_id(scope=None, workspace_id=None) == "workspace-a"
    assert service._resolve_scoped_workspace_id(scope="global", workspace_id=None) is None
    assert service._resolve_scoped_workspace_id(scope="workspace", workspace_id=None) == "workspace-a"
    assert service._resolve_scoped_workspace_id(scope="workspace", workspace_id="workspace-b") == "workspace-b"


def test_management_service_resolve_scoped_workspace_id_requires_workspace_context_for_workspace_scope(tmp_path) -> None:
    service = ManagementService(
        ApplicationContext(memory_path=tmp_path),
        cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)),
    )

    with pytest.raises(ValueError, match="workspace_id_required_for_workspace_scope"):
        service._resolve_scoped_workspace_id(scope="workspace", workspace_id=None)


@pytest.mark.parametrize(
    "task_name",
    [
        "project-manager",
        "fact-checker",
        "deduplicator",
    ],
)
def test_management_service_redirects_manual_cleanup_aliases_to_memory_curator(db_manager, task_name: str) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    service = _build_management_service(
        db_manager,
        workspace_id="workspace-a",
        repository=repository,
        task_queue=task_queue,
    )

    payload = service.enqueue_background_task(task_name, force=False)

    assert payload["status"] == "enqueued"
    assert payload["task"]["task_name"] == "memory-curator"
    assert payload["redirected_from_task_name"] == task_name


@pytest.mark.parametrize("task_name", ["sample-task", "sample-task"])
def test_management_service_rejects_retired_maintenance_agents_as_unknown(db_manager, task_name: str) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    service = _build_management_service(
        db_manager,
        workspace_id="workspace-a",
        repository=repository,
        task_queue=task_queue,
    )

    with pytest.raises(ValueError, match=f"unknown_background_task:{task_name}"):
        service.enqueue_background_task(task_name, force=False)
    assert task_queue.list_open_tasks_any_workspace("memory-curator") == []


def test_management_service_force_enqueues_open_cleanup_task(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    service = _build_management_service(
        db_manager,
        workspace_id="workspace-a",
        repository=repository,
        task_queue=task_queue,
    )

    first = service.enqueue_background_task("memory-curator", force=False)
    forced = service.enqueue_background_task("memory-curator", force=True)

    assert first["status"] == "enqueued"
    assert forced["status"] == "enqueued"
    assert forced["created"] is True
    assert forced["task"]["id"] != first["task"]["id"]
    assert len(task_queue.list_open_tasks_any_workspace("memory-curator")) == 2


def test_management_service_force_enqueues_cleanup_alias(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    service = _build_management_service(
        db_manager,
        workspace_id="workspace-a",
        repository=repository,
        task_queue=task_queue,
    )

    first = service.enqueue_background_task("fact-checker", force=False)
    second = service.enqueue_background_task("memory-curator", force=False)
    forced = service.enqueue_background_task("fact-checker", force=True)

    assert first["status"] == "enqueued"
    assert second["status"] == "already_pending"
    assert forced["status"] == "enqueued"
    assert forced["created"] is True
    assert second["task"]["id"] == first["task"]["id"]
    assert forced["task"]["id"] != first["task"]["id"]
    assert first["redirected_from_task_name"] == "fact-checker"
    assert forced["redirected_from_task_name"] == "fact-checker"
    assert len(task_queue.list_open_tasks_any_workspace("memory-curator")) == 2


def test_management_service_groups_manual_cleanup_aliases_in_run_all(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    service = _build_management_service(
        db_manager,
        workspace_id="workspace-a",
        repository=repository,
        task_queue=task_queue,
    )

    results = service.enqueue_all_background_tasks(force=False)

    task_names = {result["task"]["task_name"] for result in results}
    assert task_names == {
        "ingest-system1",
        "memory-curator",
        "sweeper",
    }
    curator_result = next(result for result in results if result["task"]["task_name"] == "memory-curator")
    assert curator_result["redirected_from_task_names"] == [
        "project-manager",
        "fact-checker",
        "deduplicator",
    ]


def test_terminate_process_escalates_to_sigkill_when_sigterm_does_not_exit(monkeypatch) -> None:
    sent_signals: list[tuple[str, str, bool]] = []
    wait_deadlines: list[float] = []
    alive_states = iter([True])

    monkeypatch.setattr("mcp_memory.management.service.time.monotonic", iter([0.0, 0.2, 0.4]).__next__)
    monkeypatch.setattr("mcp_memory.management.service._is_process_alive", lambda pid: next(alive_states))
    monkeypatch.setattr(
        "mcp_memory.management.service._send_process_signal",
        lambda pid, sig, *, scope, suppress_permission_errors=False: sent_signals.append(
            (sig.name, scope, suppress_permission_errors)
        ) or (None, True),
    )

    def _fake_wait(process_id: int, *, deadline: float, poll_interval_seconds: float, is_process_running) -> None:
        wait_deadlines.append(deadline)
        if len(wait_deadlines) == 1:
            raise RuntimeError("timeout")

    monkeypatch.setattr("mcp_memory.management.service._wait_for_process_exit", _fake_wait)

    result = __import__("mcp_memory.management.service", fromlist=["_terminate_process"])._terminate_process(1234)

    assert result is True
    assert sent_signals == [
        ("SIGTERM", "pid", True),
        ("SIGKILL", "pid", True),
    ]
    assert wait_deadlines == pytest.approx([1.0, 1.2])
