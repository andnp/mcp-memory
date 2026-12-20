import logging
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from mcp_memory.application.ports import MemorySearchPort
from mcp_memory.config import Config, StorageCacheMode
from mcp_memory.context import ApplicationContext
from mcp_memory.core.journal import System1Journal
from mcp_memory.core.ports import (
    MemoryIDResolutionPort,
    ReadCacheValidationPort,
    SearchHealthPort,
    StartupHealthPort,
)
from mcp_memory.daemon_models import DaemonControllerView
from mcp_memory.daemon_ports import ManagementControllerPort
from mcp_memory.embedding_repair_store import SQLiteEmbeddingRepairQueue
from mcp_memory.embeddings import EmbedderStatus, SQLiteVectorStore
from mcp_memory.management.capabilities import ManagementCapabilities
from mcp_memory.management.health_reporting import build_embedding_status
from mcp_memory.management.models import ExecutionAttemptHealthPayload, NerdMetricsPayload
from mcp_memory.management.service import ManagementService
from mcp_memory.operational_store_rows import EmbeddingIntegrityEventSummary
from mcp_memory.provider_usage_store import ProviderUsageRepository
from mcp_memory.relational.repository import RelationalMemoryRepository
from mcp_memory.relational.search import RelationalMemorySearchService
from mcp_memory.runtime_logging import SQLiteStructuredLogHandler
from mcp_memory.storage.sqlite_task_queue import (
    SQLiteTaskQueue,
)
from mcp_memory.storage.sqlite_work_item_store import SQLiteWorkItemRepository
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


def test_management_search_uses_retrieval_facade_without_surfacing(db_manager, monkeypatch) -> None:
    repository = RelationalMemoryRepository(db_manager)
    native_search = RelationalMemorySearchService(repository, Config())
    context = ApplicationContext(
        config=Config(),
        workspace_id="workspace-a",
        memory_path=db_manager.db_path.parent,
        db_manager=db_manager,
        repository=repository,
        relational_search=native_search,
    )
    service = ManagementService(
        context,
        cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)),
    )
    record = repository.create_memory(
        title="Facade management result",
        content="Management retrieval facade routing.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
    )
    assert record is not None

    def native_search_is_forbidden(*args, **kwargs):
        raise AssertionError("management search bypassed the retrieval facade")

    monkeypatch.setattr(native_search, "search_memories", native_search_is_forbidden)

    payload = service.search_memories(
        query="facade management",
        workspace_id="workspace-a",
        limit=5,
    )

    assert [result.title for result in payload.results] == ["Facade management result"]
    refreshed = repository.get_memory(record.id)
    assert refreshed is not None and refreshed.last_surfaced_at is None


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


def test_management_service_task_sampling_summary_aggregates_recent_run_utility(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    service = _build_management_service(
        db_manager,
        workspace_id="workspace-a",
        repository=repository,
        task_queue=task_queue,
    )

    task_one = task_queue.enqueue(
        "memory-curator",
        task_id="sampling-run-1",
        workspace_id="workspace-a",
        available_at=0.0,
    )
    task_two = task_queue.enqueue(
        "memory-curator",
        task_id="sampling-run-2",
        workspace_id="workspace-a",
        available_at=0.0,
    )
    task_three = task_queue.enqueue(
        "fact-checker",
        task_id="sampling-run-3",
        workspace_id="workspace-a",
        available_at=0.0,
    )

    assert task_queue.claim_next(now=10.0) is not None
    task_queue.complete(
        task_one.id,
        completed_at=12.0,
        run_result={
            "strategy_used": "semantic",
            "strategy_fallback_reason": "insufficient_candidates",
            "strategy_selection_mode": "utility_priors",
            "strategy_selection_reason": "utility prior tie-break",
            "candidate_count": 6,
            "tool_calls_executed": 4,
            "mutations": 2,
            "grouping_strategy_used": "compatibility",
        },
    )
    assert task_queue.claim_next(now=13.0) is not None
    task_queue.complete(
        task_two.id,
        completed_at=15.0,
        run_result={
            "strategy_used": "semantic",
            "strategy_selection_mode": "deterministic_scores",
            "strategy_selection_reason": "selected=semantic from deterministic scores",
            "candidate_count": 4,
            "tool_calls_executed": 1,
            "mutations": 0,
            "grouping_strategy_used": "compatibility",
            "grouping_fallback_reason": "single_group",
        },
    )
    assert task_queue.claim_next(now=16.0) is not None
    task_queue.complete(
        task_three.id,
        completed_at=18.0,
        run_result={
            "strategy_used": "lexical",
            "candidate_count": 5,
            "tool_calls_executed": 2,
            "mutations": 1,
        },
    )

    summary = service.get_task_sampling_summary(limit=10)

    assert [(row.name, row.runs, row.fallbacks) for row in summary.selection] == [
        ("semantic", 2, 1),
        ("lexical", 1, 0),
    ]
    assert [(row.name, row.runs, row.fallbacks) for row in summary.grouping] == [
        ("compatibility", 2, 1),
    ]
    assert [
        (
            row.task_name,
            row.strategy_used,
            row.runs,
            row.fallback_count,
            row.mutation_runs,
            row.total_mutations,
            row.total_tool_calls,
            row.average_candidate_count,
            row.mutation_rate,
            row.mutations_per_run,
            row.mutations_per_tool_call,
            row.no_op_runs,
            row.no_op_rate,
        )
        for row in summary.selection_utility
    ] == [
        ("fact-checker", "lexical", 1, 0, 1, 1, 2, 5.0, 1.0, 1.0, 0.5, 0, 0.0),
        ("memory-curator", "semantic", 2, 1, 1, 2, 5, 5.0, 0.5, 1.0, 0.4, 1, 0.5),
    ]
    assert [
        (
            row.task_name,
            row.strategy_selection_mode,
            row.strategy_used,
            row.reason_family,
            row.runs,
            row.fallback_count,
            row.total_mutations,
            row.total_tool_calls,
            row.average_candidate_count,
            row.no_op_runs,
            row.no_op_rate,
        )
        for row in summary.selector_behavior
    ] == [
        ("fact-checker", "unspecified", "lexical", "unknown", 1, 0, 1, 2, 5.0, 0, 0.0),
        ("memory-curator", "deterministic_scores", "semantic", "deterministic_signals", 1, 0, 0, 1, 4.0, 1, 1.0),
        ("memory-curator", "utility_priors", "semantic", "fallback", 1, 1, 2, 4, 6.0, 0, 0.0),
    ]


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


def test_operator_health_snapshot_includes_memory_tool_latency_summary(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    memory = repository.create_memory(
        title="Latency summary seed",
        content="Seed memory for read telemetry rows.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
        tags=["telemetry"],
        memory_id="memory-1",
    )
    assert memory is not None
    service = _build_management_service(
        db_manager,
        workspace_id="workspace-a",
        repository=repository,
        task_queue=task_queue,
    )

    now = time.time()
    db_manager.get_connection().executemany(
        """
        INSERT INTO memory_tool_events (
            invocation_id, workspace_id, caller_kind, event_kind, memory_id, query_text,
            result_rank, result_count, duration_ms, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            ("search-1", "workspace-a", "external", "search", None, "alpha", None, 2, 120.0, now - 5),
            ("search-1", "workspace-a", "external", "search", "memory-1", "alpha", 1, 2, 120.0, now - 5),
            ("search-2", "workspace-a", "external", "search", None, "beta", None, 0, 2400.0, now - 4),
            ("read-1", "workspace-a", "external", "read", "memory-1", None, None, None, 35.0, now - 3),
        ],
    )
    db_manager.get_connection().commit()

    snapshot = service.get_operator_health_snapshot(log_window_minutes=15)

    metrics = {metric.event_kind: metric for metric in snapshot.tool_latency.by_event_kind}
    assert snapshot.tool_latency.window_minutes == 15
    assert metrics["search"].count == 2
    assert metrics["search"].slow_count == 1
    assert metrics["search"].max_duration_ms == 2400.0
    assert metrics["read"].count == 1
    assert metrics["read"].avg_duration_ms == 35.0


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


def test_management_service_lists_prioritized_quality_cleanup_candidates(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    now = time.time() + 120.0

    trace_like = repository.create_memory(
        title="task_complete: cleanup-run-1",
        content="Operational closeout should be curated.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
        summary="Covers several cleanup follow-ups.",
        created_at=datetime.fromtimestamp(now - 300.0, tz=UTC).isoformat(),
        updated_at=datetime.fromtimestamp(now - 60.0, tz=UTC).isoformat(),
    )
    low_conversion = repository.create_memory(
        title="Low conversion memory",
        content="Useful content that still fails to convert when surfaced.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
        summary="Concrete summary.",
        tags=["quality"],
        created_at=datetime.fromtimestamp(now - 400.0, tz=UTC).isoformat(),
        updated_at=datetime.fromtimestamp(now - 120.0, tz=UTC).isoformat(),
    )
    oversized = repository.create_memory(
        title="Oversized cleanup candidate",
        content="x" * 4_500,
        workspace_ids=["workspace-a"],
        memory_type="fact",
        summary="Detailed but concrete summary.",
        tags=["durable"],
        created_at=datetime.fromtimestamp(now - 500.0, tz=UTC).isoformat(),
        updated_at=datetime.fromtimestamp(now - 180.0, tz=UTC).isoformat(),
    )
    assert trace_like is not None and low_conversion is not None and oversized is not None

    db_manager.get_connection().executemany(
        """
        INSERT INTO memory_tool_events (
            invocation_id, workspace_id, caller_kind, event_kind, memory_id, query_text,
            result_rank, result_count, duration_ms, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            ("search-1", "workspace-a", "operator", "search", None, "cleanup", None, 1, 50.0, now - 30.0),
            ("search-1", "workspace-a", "operator", "search", low_conversion.id, "cleanup", 1, 1, 50.0, now - 30.0),
            ("search-2", "workspace-a", "operator", "search", None, "cleanup", None, 1, 55.0, now - 20.0),
            ("search-2", "workspace-a", "operator", "search", low_conversion.id, "cleanup", 1, 1, 55.0, now - 20.0),
            ("search-3", "workspace-a", "operator", "search", None, "cleanup", None, 1, 60.0, now - 10.0),
            ("search-3", "workspace-a", "operator", "search", low_conversion.id, "cleanup", 1, 1, 60.0, now - 10.0),
        ],
    )
    db_manager.get_connection().commit()

    service = _build_management_service(
        db_manager,
        workspace_id="workspace-a",
        repository=repository,
        task_queue=task_queue,
    )

    candidates = service.list_quality_cleanup_candidates(window_hours=24, bucket_minutes=60, now=now, limit=10)

    assert candidates.total_candidates == 3
    assert [candidate.memory_id for candidate in candidates.candidates] == [
        trace_like.id,
        low_conversion.id,
        oversized.id,
    ]

    trace_like_candidate = candidates.candidates[0]
    assert trace_like_candidate.priority_score == 95
    assert [criterion.key for criterion in trace_like_candidate.criteria] == [
        "trace_like_memory_count",
        "generic_summary_count",
    ]
    assert [recommendation.key for recommendation in trace_like_candidate.recommendations] == [
        "trace_like_memory_count",
        "generic_summary_count",
    ]

    low_conversion_candidate = candidates.candidates[1]
    assert low_conversion_candidate.priority_score == 50
    assert [criterion.key for criterion in low_conversion_candidate.criteria] == ["low_conversion"]
    assert [recommendation.key for recommendation in low_conversion_candidate.recommendations] == ["low_conversion"]
    assert low_conversion_candidate.search_count == 3
    assert low_conversion_candidate.read_count == 0
    assert low_conversion_candidate.converted_search_count == 0
    assert low_conversion_candidate.conversion_rate == 0.0

    oversized_candidate = candidates.candidates[2]
    assert oversized_candidate.priority_score == 20
    assert [criterion.key for criterion in oversized_candidate.criteria] == ["oversized_memory_count"]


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


def test_management_service_merges_quality_and_low_conversion_criteria_per_memory(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    now = time.time() + 60.0

    candidate = repository.create_memory(
        title="Cleanup follow-up",
        content="Short durable note.",
        workspace_ids=["workspace-a"],
        memory_type="observation",
        summary="Covers related retrieval cleanup findings.",
        created_at=datetime.fromtimestamp(now - 300.0, tz=UTC).isoformat(),
        updated_at=datetime.fromtimestamp(now - 90.0, tz=UTC).isoformat(),
    )
    below_threshold = repository.create_memory(
        title="Below threshold memory",
        content="Another durable note.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
        summary="Concrete summary.",
        tags=["quality"],
        created_at=datetime.fromtimestamp(now - 200.0, tz=UTC).isoformat(),
        updated_at=datetime.fromtimestamp(now - 80.0, tz=UTC).isoformat(),
    )
    assert candidate is not None and below_threshold is not None

    db_manager.get_connection().executemany(
        """
        INSERT INTO memory_tool_events (
            invocation_id, workspace_id, caller_kind, event_kind, memory_id, query_text,
            result_rank, result_count, duration_ms, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            ("merge-search-1", "workspace-a", "operator", "search", None, "follow up", None, 1, 40.0, now - 30.0),
            ("merge-search-1", "workspace-a", "operator", "search", candidate.id, "follow up", 1, 1, 40.0, now - 30.0),
            ("merge-search-2", "workspace-a", "operator", "search", None, "follow up", None, 1, 42.0, now - 20.0),
            ("merge-search-2", "workspace-a", "operator", "search", candidate.id, "follow up", 1, 1, 42.0, now - 20.0),
            ("merge-search-3", "workspace-a", "operator", "search", None, "follow up", None, 1, 45.0, now - 10.0),
            ("merge-search-3", "workspace-a", "operator", "search", candidate.id, "follow up", 1, 1, 45.0, now - 10.0),
            ("low-threshold-1", "workspace-a", "operator", "search", None, "threshold", None, 1, 35.0, now - 25.0),
            ("low-threshold-1", "workspace-a", "operator", "search", below_threshold.id, "threshold", 1, 1, 35.0, now - 25.0),
            ("low-threshold-2", "workspace-a", "operator", "search", None, "threshold", None, 1, 36.0, now - 15.0),
            ("low-threshold-2", "workspace-a", "operator", "search", below_threshold.id, "threshold", 1, 1, 36.0, now - 15.0),
        ],
    )
    db_manager.get_connection().commit()

    service = _build_management_service(
        db_manager,
        workspace_id="workspace-a",
        repository=repository,
        task_queue=task_queue,
    )

    candidates = service.list_quality_cleanup_candidates(window_hours=24, bucket_minutes=60, now=now, limit=10)

    assert [candidate_result.memory_id for candidate_result in candidates.candidates] == [candidate.id]
    merged_candidate = candidates.candidates[0]
    assert merged_candidate.priority_score == 115
    assert [criterion.key for criterion in merged_candidate.criteria] == [
        "low_conversion",
        "generic_summary_count",
        "untagged_observation_count",
    ]
    assert [recommendation.key for recommendation in merged_candidate.recommendations] == [
        "low_conversion",
        "generic_summary_count",
        "untagged_observation_count",
    ]
    assert merged_candidate.search_count == 3
    assert merged_candidate.conversion_rate == 0.0


def test_management_service_overview_and_memory_detail(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    work_items = SQLiteWorkItemRepository(db_manager)
    embedding_repair_queue = SQLiteEmbeddingRepairQueue(db_manager)
    handler = SQLiteStructuredLogHandler(
        db_manager=db_manager,
        workspace_id="workspace-a",
        source="daemon",
    )
    relational_search = RelationalMemorySearchService(
        repository,
        config=__import__("mcp_memory.config", fromlist=["Config"]).Config(),
        embedder=None,
        vector_store=SQLiteVectorStore(db_manager),
        task_queue=task_queue,
        work_items=work_items,
        embedding_repair_queue=embedding_repair_queue,
        background_repair_wait_seconds=5.0,
    )

    primary = repository.create_memory(
        title="Dashboard plan",
        content="Expose overview metrics and a memory detail view.",
        workspace_ids=["workspace-a"],
        memory_type="plan",
        tags=["dashboard", "api"],
        status="active",
    )
    secondary = repository.create_memory(
        title="Dashboard legacy plan",
        content="An older plan that has been replaced.",
        workspace_ids=["workspace-a"],
        memory_type="plan",
        tags=["dashboard"],
        status="stale",
    )
    assert primary is not None and secondary is not None

    repository.add_link(primary.id, secondary.id, "SUPERSEDES", "Replaced during epic 6")
    repository.record_access(primary.id, access_score=1.0, accessed_at="2026-03-15T10:00:00+00:00", increment_read_count=True)
    repository.record_access(primary.id, access_score=2.0, accessed_at="2026-03-15T10:05:00+00:00", increment_read_count=True)
    repository.record_access(secondary.id, access_score=1.0, accessed_at="2026-03-15T10:10:00+00:00", increment_read_count=True)

    task = task_queue.enqueue(
        "summarize-memory",
        task_id="task-1",
        workspace_id="workspace-a",
        available_at=0.0,
    )
    assert task_queue.claim_next(now=10.0) is not None
    task_queue.fail_permanently(task.id, "summary provider offline", failed_at=11.0)
    completed = task_queue.enqueue(
        "deduplicator",
        task_id="task-2",
        workspace_id="workspace-a",
        available_at=0.0,
    )
    assert task_queue.claim_next(now=12.0) is not None
    task_queue.complete(
        completed.id,
        completed_at=14.0,
        run_result={
            "merged": 1,
            "requested_strategy": "semantic",
            "strategy_used": "semantic",
            "candidate_count": 8,
            "sampled_memory_ids": [primary.id],
        },
    )
    handler.emit(
        logging.LogRecord(
            name="mcp_memory.tests",
            level=logging.WARNING,
            pathname=__file__,
            lineno=42,
            msg="daemon log row",
            args=(),
            exc_info=None,
        )
    )
    db_manager.get_connection().executemany(
        "INSERT INTO runtime_logs (workspace_id, source, logger_name, level, message, created_at, data_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "workspace-a",
                "daemon",
                "mcp_memory.core.provider_policy",
                "WARNING",
                "Provider routing exhausted all configured routes",
                time.time(),
                '{"extra":{"task_name":"memory-curator","candidate_routes":["gemini-cheap","copilot-mini"]}}',
            ),
            (
                "workspace-a",
                "daemon",
                "mcp_memory.core.provider_policy",
                "WARNING",
                "Legacy fallback provider is unavailable due to admission control",
                time.time(),
                '{"extra":{"task_name":"memory-curator","reason":"provider_quota_exhausted"}}',
            ),
        ],
    )
    db_manager.get_connection().executemany(
        "INSERT INTO provider_policy_events (workspace_id, task_name, task_id, event_kind, warning_kind, provider_key, provider_name, model_name, route_key, candidate_routes_json, reason_category, reason_code, retry_delay_seconds, warning_suppressed, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "workspace-a",
                "memory-curator",
                None,
                "route_exhausted",
                "provider_routing_exhausted",
                None,
                None,
                None,
                None,
                '["gemini-cheap","copilot-mini"]',
                None,
                None,
                None,
                1,
                time.time(),
            ),
            (
                "workspace-a",
                "memory-curator",
                None,
                "legacy_fallback_denied",
                "legacy_fallback_denied",
                None,
                None,
                None,
                None,
                '[]',
                "upstream",
                "provider_quota_exhausted",
                90.0,
                0,
                time.time(),
            ),
            (
                "workspace-a",
                "memory-curator",
                None,
                "route_skipped",
                None,
                "gemini-cli",
                "Gemini CLI",
                "gemini-3-flash-preview",
                "gemini-cheap",
                '[]',
                "upstream",
                "provider_quota_exhausted",
                90.0,
                0,
                time.time(),
            ),
        ],
    )
    db_manager.get_connection().execute(
        "INSERT INTO provider_usage (workspace_id, task_name, provider_key, provider_name, model_name, status, duration_seconds, created_at, error_text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("workspace-a", "memory-curator", "gemini-cli", "Gemini CLI", "gemini-3-flash-preview", "success", 0.25, time.time(), None),
    )
    db_manager.get_connection().execute(
        "INSERT INTO provider_usage (workspace_id, task_name, task_id, provider_key, provider_name, model_name, status, duration_seconds, created_at, error_text, input_tokens, output_tokens, total_tokens, token_usage_source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "workspace-a",
            "memory-curator",
            "task-token-usage",
            "copilot-cli",
            "Copilot CLI",
            "gpt-5",
            "success",
            1.0,
            time.time() - 10.0,
            None,
            8,
            5,
            13,
            "test",
        ),
    )
    db_manager.get_connection().execute(
        "INSERT INTO provider_usage (workspace_id, task_name, provider_key, provider_name, model_name, status, duration_seconds, created_at, error_text, reason_category, reason_code, retry_delay_seconds) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "workspace-a",
            "memory-curator",
            "gemini-cli",
            "Gemini CLI",
            "gemini-3-flash-preview",
            "skipped",
            0.0,
            time.time(),
            "quota reset pending",
            "upstream",
            "provider_quota_exhausted",
            90.0,
        ),
    )
    db_manager.get_connection().execute(
        "INSERT OR REPLACE INTO provider_admission_state (provider_key, model_name, reason_category, reason_code, error_text, retry_delay_seconds, active_until, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "gemini-cli",
            "gemini-3-flash-preview",
            "upstream",
            "provider_quota_exhausted",
            "quota reset pending",
            90.0,
            time.time() + 90.0,
            time.time(),
        ),
    )
    db_manager.get_connection().execute(
        "INSERT INTO provider_usage (workspace_id, task_name, provider_key, provider_name, model_name, status, duration_seconds, created_at, error_text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("workspace-b", "memory-curator", "copilot-mini", "Copilot CLI", "gpt-5-mini", "success", 0.5, time.time(), None),
    )
    embedding_repair_queue.enqueue_unique(
        memory_id=primary.id,
        workspace_id=None,
        model_name="demo-model",
        memory_updated_at=primary.updated_at,
    )
    db_manager.get_connection().commit()

    ctx = ApplicationContext(
        workspace_id="workspace-a",
        memory_path=db_manager.db_path.parent,
        db_manager=db_manager,
        repository=repository,
        task_queue=task_queue,
        work_items=work_items,
        embedding_repair_queue=embedding_repair_queue,
        relational_search=relational_search,
    )
    controller = cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1))
    service = ManagementService(ctx, controller)

    overview = service.get_overview()
    detail = service.get_memory_detail(primary.id)
    health = service.get_health()
    nerd_metrics = service.get_nerd_metrics(window_hours=24, bucket_minutes=60, now=time.time())
    filtered_logs = service.list_logs(query="daemon", source="daemon")
    summary = service.summarize_logs(source="daemon")
    prune_result = service.prune_logs(max_runtime_logs=1, max_log_age_days=30)
    after_prune = service.list_logs(limit=10)

    assert overview.memories.total == 2
    assert overview.memories.by_status == {"active": 1, "stale": 1}
    assert overview.memory_metrics.total_memories == 2
    assert overview.memory_metrics.thought_buffer_entries == 0
    assert overview.token_usage.total_tokens_last_day == 13
    assert sum(row.input_tokens_last_day for row in overview.provider_usage) == 8
    assert overview.token_usage.output_tokens_last_day == 5
    assert overview.agent_runs[0].task_name == "ingest-system1"
    assert overview.provider_usage[0].provider_key == "gemini-cli"
    assert overview.provider_usage[0].task_name == "memory-curator"
    assert overview.provider_usage[0].calls_last_hour == 1
    assert overview.provider_usage[0].skips_last_day == 1
    assert overview.provider_usage[0].top_skip_reason_last_day == "provider_quota_exhausted"
    assert overview.provider_usage[0].active_admission_reason == "provider_quota_exhausted"
    assert {item.provider_key for item in overview.provider_usage} == {"gemini-cli", "copilot-cli", "copilot-mini"}
    assert overview.tasks.failed_count == 1
    deduplicator = next(agent for agent in overview.agent_runs if agent.task_name == "deduplicator")
    assert deduplicator.last_result_metadata.strategy_used == "semantic"
    assert deduplicator.last_result_metadata.candidate_count == 8
    assert deduplicator.last_result_metadata.sampled_memory_ids == [primary.id]
    assert any(run.result_metadata.strategy_used == "semantic" for run in overview.recent_agent_runs)
    assert overview.failed_tasks[0]["last_error"] == "summary provider offline"
    assert any(record.message == "daemon log row" for record in overview.recent_logs)
    assert overview.recent_logs[0].source == "daemon"
    assert [record.id for record in overview.top_read_memories] == [primary.id, secondary.id]
    assert [record.read_count for record in overview.top_read_memories] == [2, 1]
    assert [record.id for record in overview.top_read_memories_active] == [primary.id]
    assert [record.read_count for record in overview.top_read_memories_active] == [2]
    assert any(log.logger_name == "mcp_memory.tests" for log in filtered_logs.logs)
    assert summary.total == 3
    assert summary.by_level == {"WARNING": 3}
    assert summary.by_source == {"daemon": 3}
    assert prune_result.deleted == 2
    assert prune_result.max_runtime_logs == 1
    assert len(after_prune.logs) == 1
    assert detail.record["id"] == primary.id
    assert detail.relationships["outgoing"][0]["link_type"] == "SUPERSEDES"
    assert detail.superseded[0]["id"] == secondary.id
    assert overview.failed_tasks[0]["status"] == "failed"
    assert health.runtime_active is True
    assert health.search.background_repair_enabled is True
    assert health.search.background_repair_wait_seconds == 5.0
    assert health.search.queued_repair_backlog_count == 0
    assert health.search.running_repair_count == 0
    assert nerd_metrics.graph_topology.total_memories == 2
    assert nerd_metrics.graph_topology.total_links == 1
    assert nerd_metrics.graph_topology.link_type_counts == {"SUPERSEDES": 1}
    assert nerd_metrics.graph_topology.orphan_rate == 0.0
    assert nerd_metrics.memory_lifecycle.by_status == {"active": 1, "stale": 1}
    assert nerd_metrics.memory_lifecycle.by_type == {"plan": 2}
    assert nerd_metrics.memory_lifecycle.cold_memory_count == 0
    assert nerd_metrics.search_quality.semantic_enabled is False
    assert nerd_metrics.search_quality.graph_supported_rate == 0.0
    curator_route = next(item for item in nerd_metrics.route_audit if item.task_name == "memory-curator")
    summarize_route = next(item for item in nerd_metrics.route_audit if item.task_name == "summarize-memory")
    assert curator_route.task_class == "premium_agentic"
    assert curator_route.recent_provider_key == "gemini-cli"
    assert summarize_route.task_class == "deterministic"
    assert summarize_route.resolved_provider_key is None
    assert nerd_metrics.provider_policy.stats[0].key == "provider_policy_route_exhaustion_count"
    assert nerd_metrics.provider_policy.stats[0].value == 1.0
    assert nerd_metrics.provider_policy.stats[1].value == 1.0
    assert nerd_metrics.provider_policy.stats[2].value == 1.0
    assert nerd_metrics.provider_policy.stats[3].key == "provider_policy_warning_suppressed_count"
    assert nerd_metrics.provider_policy.stats[3].value == 1.0
    provider_policy_task = next(item for item in nerd_metrics.provider_policy.by_task if item.task_name == "memory-curator")
    assert provider_policy_task.route_exhaustion_count == 1
    assert provider_policy_task.legacy_fallback_denied_count == 1
    assert provider_policy_task.admission_skip_count == 1
    assert provider_policy_task.top_skip_provider_key == "gemini-cli"
    assert provider_policy_task.top_skip_reason_code == "provider_quota_exhausted"
    provider_policy_provider = next(item for item in nerd_metrics.provider_policy.by_provider if item.provider_key == "gemini-cli")
    assert provider_policy_provider.admission_skip_count == 1
    assert provider_policy_provider.top_task_name == "memory-curator"
    assert provider_policy_provider.top_reason_code == "provider_quota_exhausted"
    assert provider_policy_provider.active_admission_reason == "provider_quota_exhausted"
    assert any(stat.key == "orphan_rate" for stat in nerd_metrics.stats)
    assert any(stat.key == "total_tokens_last_day" and stat.value == 13.0 for stat in nerd_metrics.stats)
    assert all(alert.key != "curator_route_fallback" for alert in nerd_metrics.alerts)


def test_management_service_can_cancel_running_task_and_list_conversations(db_manager, monkeypatch) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    task = task_queue.enqueue(
        "memory-curator",
        task_id="task-cancel-1",
        workspace_id="workspace-a",
        available_at=0.0,
    )
    assert task_queue.claim_next(now=10.0) is not None
    task_queue.set_running_process(task.id, subprocess_pid=4321, request_id="req-123", updated_at=11.0)

    db_manager.get_connection().execute(
        "INSERT INTO ai_conversations (request_id, attempt, workspace_id, task_name, task_id, provider_key, provider_name, model_name, subprocess_pid, prompt_text, response_text, parsed_json, status, error_text, started_at, completed_at, duration_seconds) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "req-123",
            1,
            "workspace-a",
            "memory-curator",
            task.id,
            "gemini-cli",
            "Gemini CLI",
            "gemini-3-flash-preview",
            4321,
            "prompt text",
            '{"ok": true}',
            '{"ok": true}',
            "success",
            None,
            1.0,
            2.0,
            1.0,
        ),
    )
    db_manager.get_connection().commit()

    killed: list[int] = []
    monkeypatch.setattr("mcp_memory.management.service._terminate_process", lambda pid: killed.append(pid) or True)

    ctx = ApplicationContext(
        workspace_id="workspace-a",
        memory_path=db_manager.db_path.parent,
        db_manager=db_manager,
        repository=repository,
        task_queue=task_queue,
    )
    service = ManagementService(ctx, cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)))

    cancel_payload = service.cancel_task(task.id, cancelled_by="cli", reason="manual_cancel")
    conversations = service.list_ai_conversations(task_name="memory-curator")

    assert cancel_payload["status"] == "cancellation_requested"
    assert cancel_payload["signal_sent"] is True
    assert killed == [4321]
    assert cancel_payload["task"]["cancellation_reason"] == "manual_cancel"
    assert conversations.conversations[0].request_id == "req-123"
    assert conversations.conversations[0].subprocess_pid == 4321


def test_management_service_lists_reconciled_terminal_conversation_status(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    provider_usage = ProviderUsageRepository(db_manager, workspace_id="workspace-a")

    provider_usage.record_conversation(
        request_id="req-terminal",
        attempt=1,
        task_name="ingest-system1",
        task_id="task-terminal",
        provider_key="gemini-cli",
        provider_name="Gemini CLI",
        model_name="gemini-3-flash-preview",
        subprocess_pid=2222,
        prompt_text="prompt text",
        response_text="",
        parsed=None,
        status="running",
        error_text=None,
        started_at=10.0,
        completed_at=10.0,
    )
    provider_usage.reconcile_running_task_conversations(
        task_id="task-terminal",
        status="error",
        error_text="Provider subprocess 2222 exited unexpectedly",
        completed_at=15.0,
    )

    ctx = ApplicationContext(
        workspace_id="workspace-a",
        memory_path=db_manager.db_path.parent,
        db_manager=db_manager,
        repository=repository,
        task_queue=task_queue,
    )
    service = ManagementService(ctx, cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)))

    conversations = service.list_ai_conversations(task_name="ingest-system1")

    assert conversations.conversations[0].request_id == "req-terminal"
    assert conversations.conversations[0].status == "error"
    assert conversations.conversations[0].error_text == "Provider subprocess 2222 exited unexpectedly"


def test_management_service_ignores_scheduled_tasks_for_oldest_runnable_age(db_manager) -> None:
    task_queue = SQLiteTaskQueue(db_manager)
    ctx = ApplicationContext(
        workspace_id="workspace-a",
        memory_path=db_manager.db_path.parent,
        db_manager=db_manager,
        task_queue=task_queue,
    )
    service = ManagementService(ctx, cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)))

    task_queue.enqueue(
        "ingest-system1",
        task_id="scheduled-only",
        workspace_id="workspace-a",
        available_at=time.time() + 500.0,
    )

    nerd_metrics = service.get_nerd_metrics(window_hours=24, bucket_minutes=60, now=time.time())

    assert nerd_metrics.queue_snapshot.runnable_count == 0
    assert nerd_metrics.queue_snapshot.scheduled_count == 1
    assert nerd_metrics.queue_snapshot.oldest_age_seconds == 0.0
    assert all(alert.key != "queue_oldest_age" for alert in nerd_metrics.alerts)


def test_management_service_operator_health_snapshot_aggregates_recent_signals(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    provider_usage = ProviderUsageRepository(db_manager, workspace_id=None)

    recent_iso = datetime.now(UTC).isoformat()
    repository.create_memory(
        title="Recent operator edit",
        content="Fresh memory update for snapshot reporting.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
        updated_at=recent_iso,
    )

    db_manager.get_connection().execute(
        "INSERT INTO runtime_logs (workspace_id, source, logger_name, level, message, created_at, data_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "workspace-a",
            "daemon",
            "mcp_memory.tests",
            "ERROR",
            "recent operator error",
            time.time(),
            "{}",
        ),
    )
    db_manager.get_connection().execute(
        "INSERT INTO runtime_logs (workspace_id, source, logger_name, level, message, created_at, data_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "workspace-a",
            "daemon",
            "mcp_memory.core.provider_policy",
            "WARNING",
            "Provider routing exhausted all configured routes",
            time.time(),
            '{"extra":{"task_name":"fact-checker"}}',
        ),
    )

    task = task_queue.enqueue(
        "fact-checker",
        task_id="snapshot-run-1",
        workspace_id="workspace-a",
        available_at=0.0,
    )
    assert task_queue.claim_next(now=10.0) is not None
    task_queue.complete(task.id, completed_at=12.0, run_result={"updated": 1})

    retry_task = task_queue.enqueue(
        "fact-checker",
        task_id="snapshot-run-2",
        workspace_id="workspace-a",
        available_at=0.0,
    )
    assert task_queue.claim_next(now=13.0) is not None
    task_queue.fail(retry_task.id, "retry me", retry_delay_seconds=30.0, failed_at=14.0)

    db_manager.get_connection().execute(
        "INSERT INTO provider_policy_events (workspace_id, task_name, task_id, event_kind, warning_kind, provider_key, provider_name, model_name, route_key, candidate_routes_json, reason_category, reason_code, retry_delay_seconds, warning_suppressed, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "workspace-a",
            "fact-checker",
            task.id,
            "route_exhausted",
            "provider_routing_exhausted",
            None,
            None,
            None,
            None,
            '["gemini-cheap","copilot-mini"]',
            None,
            None,
            None,
            0,
            time.time(),
        ),
    )
    db_manager.get_connection().execute(
        "INSERT INTO provider_usage (workspace_id, task_name, provider_key, provider_name, model_name, status, duration_seconds, created_at, error_text, reason_category, reason_code, retry_delay_seconds) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "workspace-a",
            "fact-checker",
            "gemini-cli",
            "Gemini CLI",
            "gemini-3-flash-preview",
            "skipped",
            0.0,
            time.time(),
            "quota reset pending",
            "upstream",
            "provider_quota_exhausted",
            90.0,
        ),
    )

    provider_usage.record_conversation(
        request_id="snapshot-conversation",
        attempt=1,
        task_name="fact-checker",
        task_id=task.id,
        provider_key="gemini-cli",
        provider_name="Gemini CLI",
        model_name="gemini-3-flash-preview",
        subprocess_pid=1111,
        prompt_text="prompt",
        response_text="response",
        parsed=None,
        status="error",
        error_text="provider timeout",
        started_at=time.time() - 30.0,
        completed_at=time.time() - 20.0,
    )
    db_manager.get_connection().commit()

    service = _build_management_service(
        db_manager,
        workspace_id=None,
        repository=repository,
        task_queue=task_queue,
    )

    snapshot = service.get_operator_health_snapshot(
        recent_error_limit=5,
        recent_run_limit=5,
        conversation_limit=5,
        recent_memory_limit=5,
    )

    assert snapshot.status == "warn"
    assert "recent_error_logs" in snapshot.alerts
    assert "recent_task_retries" in snapshot.alerts
    assert "recent_ai_errors" in snapshot.alerts
    assert "provider_policy_churn" in snapshot.alerts
    assert snapshot.logs.by_level["ERROR"] == 1
    assert snapshot.logs.recent_errors[0].message == "recent operator error"
    assert snapshot.warnings.total == 1
    assert snapshot.warnings.recent[0].logger_name == "mcp_memory.core.provider_policy"
    assert snapshot.tasks.recent_status_counts == {"completed": 1, "retry": 1}
    assert [run.task_id for run in snapshot.tasks.recent] == [retry_task.id, task.id]
    assert snapshot.tasks.recent_failure_count == 0
    assert snapshot.tasks.recent_retry_count == 1
    assert snapshot.tasks.recent_retries[0].task_id == retry_task.id
    assert snapshot.conversations.by_status == {"error": 1}
    assert snapshot.conversations.recent[0].request_id == "snapshot-conversation"
    assert snapshot.memory_activity.updated_last_15_minutes == 1
    assert snapshot.memory_activity.recent[0].title == "Recent operator edit"
    provider_policy_stats = {stat.key: stat.value for stat in snapshot.provider_policy.stats}
    assert provider_policy_stats["provider_policy_route_exhaustion_count"] == 1.0
    assert provider_policy_stats["provider_policy_admission_skip_count"] == 1.0
    assert snapshot.provider_policy.by_task[0].task_name == "fact-checker"


def test_management_service_operator_health_snapshot_applies_conversation_and_memory_windows(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    provider_usage = ProviderUsageRepository(db_manager, workspace_id="workspace-a")
    now = time.time()

    recent_memory = repository.create_memory(
        title="Recent memory",
        content="Updated within 15 minutes.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
        updated_at=(datetime.now(UTC) - timedelta(minutes=5)).isoformat(),
    )
    hour_memory = repository.create_memory(
        title="Hour memory",
        content="Updated within an hour.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
        updated_at=(datetime.now(UTC) - timedelta(minutes=45)).isoformat(),
    )
    day_memory = repository.create_memory(
        title="Day memory",
        content="Updated within a day.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
        updated_at=(datetime.now(UTC) - timedelta(hours=23)).isoformat(),
    )
    stale_memory = repository.create_memory(
        title="Stale memory",
        content="Outside the one-day window.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
        updated_at=(datetime.now(UTC) - timedelta(days=2)).isoformat(),
    )
    assert recent_memory is not None
    assert hour_memory is not None
    assert day_memory is not None
    assert stale_memory is not None

    provider_usage.record_conversation(
        request_id="recent-success",
        attempt=1,
        task_name="sample-task",
        task_id="task-success",
        provider_key="gemini-cli",
        provider_name="Gemini CLI",
        model_name="gemini-3-flash-preview",
        subprocess_pid=111,
        prompt_text="prompt",
        response_text="response",
        parsed=None,
        status="success",
        error_text=None,
        started_at=now - 600.0,
        completed_at=now - 540.0,
    )
    provider_usage.record_conversation(
        request_id="recent-error",
        attempt=1,
        task_name="sample-task",
        task_id="task-error",
        provider_key="gemini-cli",
        provider_name="Gemini CLI",
        model_name="gemini-3-flash-preview",
        subprocess_pid=222,
        prompt_text="prompt",
        response_text="response",
        parsed=None,
        status="error",
        error_text="timeout",
        started_at=now - 900.0,
        completed_at=now - 840.0,
    )
    provider_usage.record_conversation(
        request_id="old-error",
        attempt=1,
        task_name="sample-task",
        task_id="task-old-error",
        provider_key="gemini-cli",
        provider_name="Gemini CLI",
        model_name="gemini-3-flash-preview",
        subprocess_pid=333,
        prompt_text="prompt",
        response_text="response",
        parsed=None,
        status="error",
        error_text="stale timeout",
        started_at=now - (26 * 3600),
        completed_at=now - (25 * 3600),
    )
    db_manager.get_connection().commit()

    service = _build_management_service(
        db_manager,
        workspace_id="workspace-a",
        repository=repository,
        task_queue=task_queue,
    )

    snapshot = service.get_operator_health_snapshot(conversation_window_hours=24)

    assert snapshot.conversations.by_status == {"error": 1, "success": 1}
    assert snapshot.conversations.total == 2
    assert snapshot.memory_activity.updated_last_15_minutes == 1
    assert snapshot.memory_activity.updated_last_hour == 2
    assert snapshot.memory_activity.updated_last_day == 3


def test_management_service_operator_health_snapshot_ignores_service_workspace_scope(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)
    provider_usage = ProviderUsageRepository(db_manager, workspace_id="workspace-a")
    now = time.time()

    repository.create_memory(
        title="Workspace A recent memory",
        content="Updated recently in workspace A.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
        updated_at=datetime.now(UTC).isoformat(),
    )
    repository.create_memory(
        title="Workspace B recent memory",
        content="Updated recently in workspace B.",
        workspace_ids=["workspace-b"],
        memory_type="fact",
        updated_at=datetime.now(UTC).isoformat(),
    )

    db_manager.get_connection().executemany(
        "INSERT INTO runtime_logs (workspace_id, source, logger_name, level, message, created_at, data_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("workspace-a", "daemon", "mcp_memory.tests", "ERROR", "workspace-a error", now - 5.0, "{}"),
            ("workspace-b", "daemon", "mcp_memory.tests", "ERROR", "workspace-b error", now - 4.0, "{}"),
        ],
    )

    task_a = task_queue.enqueue(
        "fact-checker",
        task_id="snapshot-workspace-a",
        workspace_id="workspace-a",
        available_at=0.0,
    )
    task_b = task_queue.enqueue(
        "fact-checker",
        task_id="snapshot-workspace-b",
        workspace_id="workspace-b",
        available_at=0.0,
    )
    assert task_queue.claim_next(now=10.0) is not None
    task_queue.complete(task_a.id, completed_at=11.0, run_result={"updated": 1})
    assert task_queue.claim_next(now=12.0) is not None
    task_queue.complete(task_b.id, completed_at=13.0, run_result={"updated": 1})

    provider_usage.record_conversation(
        request_id="workspace-a-conversation",
        attempt=1,
        task_name="fact-checker",
        task_id=task_a.id,
        provider_key="gemini-cli",
        provider_name="Gemini CLI",
        model_name="gemini-3-flash-preview",
        subprocess_pid=111,
        prompt_text="prompt",
        response_text="response",
        parsed=None,
        status="success",
        error_text=None,
        started_at=now - 60.0,
        completed_at=now - 50.0,
    )
    provider_usage.record_conversation(
        request_id="workspace-b-conversation",
        attempt=1,
        task_name="fact-checker",
        task_id=task_b.id,
        provider_key="gemini-cli",
        provider_name="Gemini CLI",
        model_name="gemini-3-flash-preview",
        subprocess_pid=222,
        prompt_text="prompt",
        response_text="response",
        parsed=None,
        status="error",
        error_text="timeout",
        started_at=now - 40.0,
        completed_at=now - 30.0,
    )
    db_manager.get_connection().commit()

    service = _build_management_service(
        db_manager,
        workspace_id="workspace-a",
        repository=repository,
        task_queue=task_queue,
    )

    snapshot = service.get_operator_health_snapshot(recent_run_limit=10, conversation_limit=10, recent_memory_limit=10)

    assert snapshot.logs.by_level == {"ERROR": 2}
    assert {run.task_id for run in snapshot.tasks.recent} == {task_a.id, task_b.id}
    assert snapshot.conversations.by_status == {"error": 1, "success": 1}
    assert {record.title for record in snapshot.memory_activity.recent} == {
        "Workspace A recent memory",
        "Workspace B recent memory",
    }


def test_management_service_can_record_thought_into_journal(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    journal = System1Journal(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)

    ctx = ApplicationContext(
        workspace_id="workspace-a",
        memory_path=db_manager.db_path.parent,
        db_manager=db_manager,
        journal=journal,
        repository=repository,
        task_queue=task_queue,
    )
    service = ManagementService(ctx, cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)))

    payload = service.record_thought("remember the command bar")

    assert payload["status"] == "recorded"
    pending = journal.get_pending(workspace_id="workspace-a")
    assert [entry.content for entry in pending] == ["remember the command bar"]


def test_management_service_record_thought_uses_effective_service_workspace_not_boot_runtime_info(db_manager, monkeypatch) -> None:
    repository = RelationalMemoryRepository(db_manager)
    journal = System1Journal(db_manager)
    task_queue = SQLiteTaskQueue(db_manager)

    ctx = ApplicationContext(
        workspace_id="workspace-request",
        memory_path=db_manager.db_path.parent,
        db_manager=db_manager,
        journal=journal,
        repository=repository,
        task_queue=task_queue,
    )
    service = ManagementService(ctx, cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)))
    monkeypatch.setattr(service, "_runtime_info", replace(service._runtime_info, workspace_id="workspace-boot"))

    payload = service.record_thought("remember the request workspace")
    entry = payload["entry"]

    assert payload["status"] == "recorded"
    assert isinstance(entry, dict)
    assert entry["workspace_id"] == "workspace-request"
    assert [entry.content for entry in journal.get_pending(workspace_id="workspace-request")] == [
        "remember the request workspace"
    ]
    assert journal.get_pending(workspace_id="workspace-boot") == []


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
