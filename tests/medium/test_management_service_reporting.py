from __future__ import annotations

import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from mcp_memory.daemon_ports import ManagementControllerPort
from mcp_memory.management.analytics_reporting import is_provenance_process_tag
from mcp_memory.management.service import ManagementService
from mcp_memory.mcp.runtime import create_runtime
from mcp_memory.storage.shared_read_cache import SharedReadCache
from tests.support.postgres_queries import execute_postgres, executemany_postgres

pytestmark = pytest.mark.medium


def _runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    return create_runtime(workspace_root_override=None, cwd=workspace)


def seed_embedding_integrity_events(runtime, rows: list[tuple[object, ...]]) -> None:
    executemany_postgres(
        runtime.db_manager,
        """
        INSERT INTO embedding_integrity_events (
            workspace_id, event_kind, model_name, source_kind, source_id,
            scanned_row_count, invalid_row_count, mixed_dimension_group_count,
            details_json, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        rows,
    )


def _controller() -> ManagementControllerPort:
    return cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1))


def test_management_service_overview_reports_persisted_token_usage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Overview totals include provider token usage persisted in the last day."""
    runtime = _runtime(monkeypatch, tmp_path)
    service = ManagementService(runtime, _controller())

    now = time.time()
    execute_postgres(
        runtime.db_manager,
        "INSERT INTO provider_usage (workspace_id, task_name, task_id, provider_key, provider_name, model_name, status, duration_seconds, created_at, error_text, input_tokens, output_tokens, total_tokens, token_usage_source) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        (
            runtime.workspace_id,
            "memory-curator",
            "task-token-usage",
            "copilot-cli",
            "Copilot CLI",
            "gpt-5.4-mini",
            "success",
            1.0,
            now - 10.0,
            None,
            120,
            35,
            155,
            "test",
        ),
    )

    overview = service.get_overview()

    assert overview.token_usage.total_tokens_last_day == 155
    assert sum(row.input_tokens_last_day for row in overview.provider_usage) == 120
    assert overview.token_usage.output_tokens_last_day == 35


def test_management_service_reporting_handles_empty_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An empty Postgres store reports zeroed overview and nerd metrics."""
    runtime = _runtime(monkeypatch, tmp_path)
    service = ManagementService(runtime, _controller())

    overview = service.get_overview()
    nerd_metrics = service.get_nerd_metrics(window_hours=24, bucket_minutes=60, now=100.0)

    assert overview.memories.total == 0
    assert overview.memories.by_type == {}
    assert overview.memories.by_status == {}
    assert overview.memory_metrics.total_memories == 0
    assert overview.memory_metrics.total_memory_lines == 0
    assert overview.memory_metrics.total_summary_lines == 0
    assert overview.memory_metrics.thought_buffer_entries == 0
    assert overview.token_usage.total_tokens_last_day == 0
    assert overview.token_usage.provider_calls_last_day == 0
    assert overview.queue_diagnostics == []
    assert overview.failed_tasks == []
    assert overview.provider_usage == []
    assert overview.recent_logs == []
    assert overview.top_read_memories == []
    assert overview.top_read_memories_active == []
    assert overview.tasks.by_status == {}
    assert overview.tasks.failed_count == 0
    assert nerd_metrics.graph_topology.total_memories == 0
    assert nerd_metrics.graph_topology.total_links == 0
    assert nerd_metrics.memory_lifecycle.by_status == {}
    assert nerd_metrics.composition.by_workspace == []
    assert nerd_metrics.composition.by_tag == []
    assert nerd_metrics.composition.by_content_tag == []
    assert nerd_metrics.composition.by_provenance_tag == []
    assert nerd_metrics.composition.by_type == []
    assert nerd_metrics.composition.by_status == []
    assert [bucket.count for bucket in nerd_metrics.distributions.created_age_buckets] == [0, 0, 0, 0, 0]
    assert [bucket.count for bucket in nerd_metrics.distributions.updated_age_buckets] == [0, 0, 0, 0, 0]
    assert [bucket.count for bucket in nerd_metrics.distributions.content_size_buckets] == [0, 0, 0, 0, 0]
    assert nerd_metrics.timelines.memory_activity == []
    assert nerd_metrics.maintenance.events == []
    assert nerd_metrics.lifecycle_trends.status_events == []
    assert nerd_metrics.lifecycle_trends.never_surfaced_backlog
    assert nerd_metrics.lifecycle_trends.cold_tail
    assert nerd_metrics.lifecycle_trends.quality_signals == []
    assert nerd_metrics.quality_drilldown.signals == []
    assert nerd_metrics.quality_remediation.stats == []
    assert nerd_metrics.quality_remediation.activity == []
    assert [stat.value for stat in nerd_metrics.provider_policy.stats] == [0.0, 0.0, 0.0, 0.0]
    assert nerd_metrics.provider_policy.by_task == []
    assert nerd_metrics.provider_policy.by_provider == []
    assert all(bucket.count == 0 for bucket in nerd_metrics.lifecycle_trends.never_surfaced_backlog)
    assert all(bucket.count == 0 for bucket in nerd_metrics.lifecycle_trends.cold_tail)
    assert nerd_metrics.growth_dynamics.top_tag_trends == []
    assert nerd_metrics.growth_dynamics.workspace_contribution_share == []
    assert nerd_metrics.maintenance_summary.by_family == []
    assert nerd_metrics.maintenance_summary.by_agent == []
    assert nerd_metrics.maintenance_summary.family_delta_series == []
    assert nerd_metrics.agent_throughput == []
    assert nerd_metrics.provider_latency == []


def test_management_service_surfaces_persisted_embedding_integrity_event_summary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Health and overview expose persisted embedding integrity events from Postgres."""
    runtime = _runtime(monkeypatch, tmp_path)
    service = ManagementService(runtime, _controller())

    seed_embedding_integrity_events(runtime, [
                (
                    runtime.workspace_id,
                    "integrity_scan_summary",
                    "mini-embed",
                    None,
                    None,
                    5,
                    2,
                    1,
                    '{"expected_dimension":2}',
                    100.0,
                ),
                (
                    runtime.workspace_id,
                    "blocked_fallback_write",
                    "hash:sentence-transformers/all-MiniLM-L6-v2",
                    "memory",
                    "memory-a",
                    None,
                    None,
                    None,
                    '{"reason":"fallback_embedding_persistence_blocked"}',
                    101.0,
                ),
                (
                    "workspace-b",
                    "blocked_fallback_write",
                    "hash:other-model",
                    "memory",
                    "memory-b",
                    None,
                    None,
                    None,
                    '{}',
                    102.0,
                ),
            ],)

    health = service.get_health()
    overview = service.get_overview()

    assert health.embeddings.integrity_events.total == 3
    assert health.embeddings.integrity_events.by_kind == {
        "blocked_fallback_write": 2,
        "integrity_scan_summary": 1,
    }
    assert health.embeddings.integrity_events.last_scan is not None
    assert health.embeddings.integrity_events.last_scan.model_name == "mini-embed"
    assert health.embeddings.integrity_events.last_scan.scanned_row_count == 5
    assert health.embeddings.integrity_events.last_scan.invalid_row_count == 2
    assert health.embeddings.integrity_events.last_scan.mixed_dimension_group_count == 1
    assert health.embeddings.integrity_events.last_blocked_fallback_write is not None
    assert health.embeddings.integrity_events.last_blocked_fallback_write.model_name == "hash:other-model"
    assert health.embeddings.integrity_events.last_blocked_fallback_write.source_id == "memory-b"

    assert overview.embeddings.integrity_events.total == 3
    assert overview.embeddings.integrity_events.by_kind == {
        "blocked_fallback_write": 2,
        "integrity_scan_summary": 1,
    }
    assert overview.embeddings.integrity_events.last_blocked_fallback_write is not None
    assert overview.embeddings.integrity_events.last_blocked_fallback_write.model_name == "hash:other-model"
    assert overview.embeddings.integrity_events.last_blocked_fallback_write.source_id == "memory-b"


def test_management_service_health_uses_global_embedding_integrity_summary_even_with_workspace_context(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Global integrity summary is reported even when the service has a workspace context."""
    runtime = _runtime(monkeypatch, tmp_path)
    service = ManagementService(runtime, _controller())

    seed_embedding_integrity_events(runtime, [
                (
                    None,
                    "integrity_scan_summary",
                    "mini-embed",
                    None,
                    None,
                    5,
                    2,
                    1,
                    '{"expected_dimension":2}',
                    100.0,
                ),
                (
                    None,
                    "blocked_fallback_write",
                    "hash:sentence-transformers/all-MiniLM-L6-v2",
                    "memory",
                    "memory-a",
                    None,
                    None,
                    None,
                    '{"reason":"fallback_embedding_persistence_blocked"}',
                    101.0,
                ),
                (
                    None,
                    "blocked_fallback_write",
                    "hash:other-model",
                    "memory",
                    "memory-b",
                    None,
                    None,
                    None,
                    '{}',
                    102.0,
                ),
            ],)

    health = service.get_health()
    overview = service.get_overview()

    assert health.embeddings.integrity_events.total == 3
    assert health.embeddings.integrity_events.by_kind == {
        "blocked_fallback_write": 2,
        "integrity_scan_summary": 1,
    }
    assert health.embeddings.integrity_events.last_blocked_fallback_write is not None
    assert health.embeddings.integrity_events.last_blocked_fallback_write.model_name == "hash:other-model"
    assert health.embeddings.integrity_events.last_blocked_fallback_write.source_id == "memory-b"
    assert overview.embeddings.integrity_events.total == 3
    assert overview.embeddings.integrity_events.by_kind == health.embeddings.integrity_events.by_kind
    assert overview.embeddings.integrity_events.last_blocked_fallback_write is not None
    assert overview.embeddings.integrity_events.last_blocked_fallback_write.model_name == "hash:other-model"


def test_management_service_surfaces_cache_metrics_in_health_and_overview(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Health and overview surface shared read cache metrics for a Postgres runtime."""
    runtime = _runtime(monkeypatch, tmp_path)
    assert runtime.config is not None
    runtime.config.storage.cache.enabled = True
    runtime.config.storage.cache.mode = "readonly"
    read_cache = SharedReadCache(tmp_path / "cache" / "shared_read_cache.sqlite3")

    read_cache.increment_metric("search_requests", amount=5)
    read_cache.increment_metric("fresh_exact_search_hits", amount=2)
    read_cache.increment_metric("stale_exact_search_fallbacks", amount=1)
    read_cache.increment_metric("read_requests", amount=4)
    read_cache.increment_metric("validated_read_hits", amount=3)
    read_cache.increment_metric("warmed_projection_rows", amount=7)

    service = ManagementService(
        replace(
            runtime,
            provider_usage=SimpleNamespace(
                summarize_usage=lambda workspace_id=None: [],
                list_conversations=lambda **kwargs: [],
            ),
            runtime_logs=SimpleNamespace(list_logs=lambda **kwargs: []),
            read_cache=read_cache,
        ),
        _controller(),
    )

    health = service.get_health()
    overview = service.get_overview()

    assert health.cache.state == "active"
    assert health.cache.metrics.search_requests == 5
    assert health.cache.metrics.fresh_exact_search_hits == 2
    assert health.cache.metrics.stale_exact_search_fallbacks == 1
    assert health.cache.metrics.read_requests == 4
    assert health.cache.metrics.validated_read_hits == 3
    assert health.cache.metrics.warmed_projection_rows == 7
    assert health.cache.metrics.fresh_exact_search_hit_rate == 0.4
    assert health.cache.metrics.validated_read_hit_rate == 0.75
    assert health.cache.metrics.recent.window_minutes == 15
    assert health.cache.metrics.recent.search_requests == 5
    assert health.cache.metrics.recent.stale_exact_search_fallbacks == 1
    assert health.cache.metrics.recent.read_requests == 4
    assert health.cache.metrics.recent.validated_read_hits == 3
    assert health.cache.metrics.recent.warmed_projection_rows == 7
    assert health.cache.metrics.recent.fresh_exact_search_hit_rate == 0.4
    assert health.cache.metrics.recent.validated_read_hit_rate == 0.75

    assert overview.cache.state == "active"
    assert overview.cache.metrics.search_requests == 5
    assert overview.cache.metrics.read_requests == 4
    assert overview.cache.metrics.warmed_projection_rows == 7
    assert overview.cache.metrics.recent.search_requests == 5
    assert overview.cache.metrics.recent.read_requests == 4
    assert overview.cache.metrics.recent.warmed_projection_rows == 7


def test_management_service_overview_is_global_even_from_workspace_context(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runtime = _runtime(monkeypatch, tmp_path)
    repository = runtime.repository
    task_queue = runtime.task_queue

    memory_a = repository.create_memory(
        title="Workspace A fact",
        content="Only workspace A should see this by default.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
        created_at="1970-01-01T00:00:01+00:00",
        updated_at="1970-01-01T00:00:01+00:00",
    )
    memory_b = repository.create_memory(
        title="Workspace B fact",
        content="Only global scope or workspace B should see this.",
        workspace_ids=["workspace-b"],
        memory_type="fact",
        created_at="1970-01-01T00:00:02+00:00",
        updated_at="1970-01-01T00:00:02+00:00",
    )
    assert memory_a is not None and memory_b is not None

    executemany_postgres(
        runtime.db_manager,
        "INSERT INTO provider_usage (workspace_id, task_name, provider_key, provider_name, model_name, status, duration_seconds, created_at, error_text) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
        [
            ("workspace-a", "memory-curator", "gemini-cli", "Gemini CLI", "gemini-3-flash-preview", "success", 0.25, 10.0, None),
            ("workspace-b", "memory-curator", "copilot-mini", "Copilot CLI", "gpt-5-mini", "success", 0.5, 20.0, None),
        ],
    )
    executemany_postgres(
        runtime.db_manager,
        "INSERT INTO runtime_logs (workspace_id, source, logger_name, level, message, created_at, data_json) VALUES (%s, %s, %s, %s, %s, %s, %s)",
        [
            ("workspace-a", "daemon", "mcp_memory.tests", "INFO", "workspace-a log", 11.0, "{}"),
            ("workspace-b", "daemon", "mcp_memory.tests", "INFO", "workspace-b log", 21.0, "{}"),
        ],
    )
    now = time.time()
    executemany_postgres(
        runtime.db_manager,
        "INSERT INTO provider_usage (workspace_id, task_name, task_id, provider_key, provider_name, model_name, status, duration_seconds, created_at, error_text, input_tokens, output_tokens, total_tokens, token_usage_source) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        [
            ("workspace-a", "memory-curator", "task-a", "copilot-mini", "Copilot CLI", "gpt-5", "success", 1.0, now - 60.0, None, 1, 2, 3, "test"),
            ("workspace-b", "memory-curator", "task-b", "copilot-mini", "Copilot CLI", "gpt-5", "success", 1.0, now - 90.0, None, 2, 3, 5, "test"),
        ],
    )
    task_a = task_queue.enqueue(
        "fact-checker",
        task_id="workspace-a-maintenance",
        workspace_id="workspace-a",
        available_at=0.0,
    )
    task_b = task_queue.enqueue(
        "fact-checker",
        task_id="workspace-b-maintenance",
        workspace_id="workspace-b",
        available_at=0.0,
    )
    assert task_queue.claim_next(now=30.0) is not None
    task_queue.complete(task_a.id, completed_at=31.0, run_result={"updated": 1})
    assert task_queue.claim_next(now=32.0) is not None
    task_queue.complete(task_b.id, completed_at=33.0, run_result={"updated": 2})

    scoped_service = ManagementService(replace(runtime, workspace_id="workspace-a"), _controller())
    global_service = ManagementService(replace(runtime, workspace_id=None), _controller())

    scoped_overview = scoped_service.get_overview()
    global_overview = global_service.get_overview()
    scoped_nerd = scoped_service.get_nerd_metrics(window_hours=24, bucket_minutes=60, now=100.0)
    global_nerd = global_service.get_nerd_metrics(window_hours=24, bucket_minutes=60, now=100.0)

    assert scoped_overview.memories.total == 2
    assert scoped_overview.memory_metrics.total_memories == 2
    assert scoped_overview.token_usage.total_tokens_last_day == 8
    assert {record.title for record in scoped_overview.recent_memories} == {"Workspace A fact", "Workspace B fact"}
    assert {item.provider_key for item in scoped_overview.provider_usage} == {"gemini-cli", "copilot-mini"}
    assert [(item.key, item.count) for item in scoped_nerd.composition.by_workspace] == [("workspace-a", 1)]
    assert [item.task_id for item in scoped_nerd.maintenance.events] == [task_a.id]
    assert [item.key for item in scoped_nerd.growth_dynamics.workspace_contribution_share] == ["workspace-a"]
    assert scoped_nerd.growth_dynamics.workspace_contribution_share[0].buckets[-1].count == 1

    assert global_overview.memories.total == 2
    assert global_overview.memory_metrics.total_memories == 2
    assert global_overview.token_usage.total_tokens_last_day == 8
    assert {record.title for record in global_overview.recent_memories} == {"Workspace A fact", "Workspace B fact"}
    assert {item.provider_key for item in global_overview.provider_usage} == {"gemini-cli", "copilot-mini"}
    assert [(item.key, item.count) for item in global_nerd.composition.by_workspace] == [
        ("workspace-a", 1),
        ("workspace-b", 1),
    ]
    assert [item.task_id for item in global_nerd.maintenance.events] == [task_b.id, task_a.id]
    assert [item.key for item in global_nerd.growth_dynamics.workspace_contribution_share] == ["workspace-a", "workspace-b"]
    assert [item.buckets[-1].count for item in global_nerd.growth_dynamics.workspace_contribution_share] == [1, 1]


def test_management_service_nerd_metrics_accepts_global_and_workspace_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runtime = _runtime(monkeypatch, tmp_path)
    repository = runtime.repository

    repository.create_memory(
        title="Workspace A fact",
        content="Scoped to workspace A.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
        created_at="1970-01-01T00:00:01+00:00",
        updated_at="1970-01-01T00:00:01+00:00",
    )
    repository.create_memory(
        title="Workspace B fact",
        content="Scoped to workspace B.",
        workspace_ids=["workspace-b"],
        memory_type="fact",
        created_at="1970-01-01T00:00:02+00:00",
        updated_at="1970-01-01T00:00:02+00:00",
    )

    executemany_postgres(
        runtime.db_manager,
        "INSERT INTO provider_usage (workspace_id, task_name, provider_key, provider_name, model_name, status, duration_seconds, created_at, error_text) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
        [
            ("workspace-a", "memory-curator", "gemini-cli", "Gemini CLI", "gemini-3-flash-preview", "success", 0.25, 10.0, None),
            ("workspace-b", "memory-curator", "copilot-mini", "Copilot CLI", "gpt-5-mini", "success", 0.5, 20.0, None),
        ],
    )

    service = ManagementService(replace(runtime, workspace_id="workspace-a"), _controller())

    default_metrics = service.get_nerd_metrics(window_hours=24, bucket_minutes=60, now=100.0)
    global_metrics = service.get_nerd_metrics(scope="global", window_hours=24, bucket_minutes=60, now=100.0)
    workspace_override_metrics = service.get_nerd_metrics(
        scope="workspace",
        workspace_id="workspace-b",
        window_hours=24,
        bucket_minutes=60,
        now=100.0,
    )

    assert default_metrics.graph_topology.total_memories == 1
    assert [(item.key, item.count) for item in default_metrics.composition.by_workspace] == [("workspace-a", 1)]
    assert [item.provider_key for item in default_metrics.provider_latency] == ["gemini-cli"]

    assert global_metrics.graph_topology.total_memories == 2
    assert [(item.key, item.count) for item in global_metrics.composition.by_workspace] == [
        ("workspace-a", 1),
        ("workspace-b", 1),
    ]
    assert {item.provider_key for item in global_metrics.provider_latency} == {"gemini-cli", "copilot-mini"}

    assert workspace_override_metrics.graph_topology.total_memories == 1
    assert [(item.key, item.count) for item in workspace_override_metrics.composition.by_workspace] == [("workspace-b", 1)]
    assert [item.provider_key for item in workspace_override_metrics.provider_latency] == ["copilot-mini"]


def test_management_service_nerd_metrics_composition_distributions_and_timelines(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runtime = _runtime(monkeypatch, tmp_path)
    repository = runtime.repository
    now = datetime(2026, 3, 19, 12, 0, tzinfo=UTC)

    repository.create_memory(
        title="Fresh fact",
        content="a" * 120,
        workspace_ids=["workspace-a"],
        tags=["alpha", "shared"],
        memory_type="fact",
        status="active",
        created_at=(now - timedelta(hours=6)).isoformat(),
        updated_at=(now - timedelta(hours=2)).isoformat(),
    )
    repository.create_memory(
        title="Recent plan",
        content="b" * 2_000,
        workspace_ids=["workspace-a"],
        tags=["beta", "shared"],
        memory_type="plan",
        status="stale",
        created_at=(now - timedelta(days=2)).isoformat(),
        updated_at=(now - timedelta(hours=20)).isoformat(),
    )
    repository.create_memory(
        title="Older reflection",
        content="c" * 7_000,
        workspace_ids=["workspace-a"],
        tags=["alpha", "gamma"],
        memory_type="reflection",
        status="degraded",
        created_at=(now - timedelta(days=40)).isoformat(),
        updated_at=(now - timedelta(days=10)).isoformat(),
    )
    repository.create_memory(
        title="Other workspace fact",
        content="d" * 500,
        workspace_ids=["workspace-b"],
        tags=["beta", "excluded"],
        memory_type="fact",
        status="archived",
        created_at=(now - timedelta(days=5)).isoformat(),
        updated_at=(now - timedelta(days=1)).isoformat(),
    )

    service = ManagementService(replace(runtime, workspace_id="workspace-a"), _controller())

    nerd_metrics = service.get_nerd_metrics(window_hours=24 * 45, bucket_minutes=24 * 60, now=now.timestamp())

    assert [(item.key, item.count) for item in nerd_metrics.composition.by_workspace] == [("workspace-a", 3)]
    assert [(item.key, item.count) for item in nerd_metrics.composition.by_type] == [
        ("fact", 1),
        ("plan", 1),
        ("reflection", 1),
    ]
    assert [(item.key, item.count) for item in nerd_metrics.composition.by_status] == [
        ("active", 1),
        ("degraded", 1),
        ("stale", 1),
    ]
    assert [(item.key, item.count) for item in nerd_metrics.composition.by_tag] == [
        ("alpha", 2),
        ("shared", 2),
        ("beta", 1),
        ("gamma", 1),
    ]

    assert [(bucket.key, bucket.count) for bucket in nerd_metrics.distributions.created_age_buckets] == [
        ("lt_1d", 1),
        ("1d_to_7d", 1),
        ("7d_to_30d", 0),
        ("30d_to_90d", 1),
        ("gte_90d", 0),
    ]
    assert [(bucket.key, bucket.count) for bucket in nerd_metrics.distributions.updated_age_buckets] == [
        ("lt_1d", 2),
        ("1d_to_7d", 0),
        ("7d_to_30d", 1),
        ("30d_to_90d", 0),
        ("gte_90d", 0),
    ]
    assert [(bucket.key, bucket.count) for bucket in nerd_metrics.distributions.content_size_buckets] == [
        ("0b_to_255b", 1),
        ("256b_to_1kb", 0),
        ("1kb_to_4kb", 1),
        ("4kb_to_16kb", 1),
        ("gte_16kb", 0),
    ]

    assert sum(bucket.created_count for bucket in nerd_metrics.timelines.memory_activity) == 3
    assert sum(bucket.updated_count for bucket in nerd_metrics.timelines.memory_activity) == 3
    assert nerd_metrics.timelines.memory_activity[-1].total_content_bytes == 9_120


def test_management_service_classifies_provenance_process_tags_and_splits_composition(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runtime = _runtime(monkeypatch, tmp_path)
    repository = runtime.repository

    repository.create_memory(
        title="Tagged fact",
        content="Tagged content.",
        workspace_ids=["workspace-a"],
        tags=[
            "alpha",
            "system1",
            "system1-appended",
            "auto-ingested",
            "auto-defragmented",
            "merged-by-deduplicator",
            "deduplicator-task-123",
            "planner-session",
            "code-session",
            "workflow",
            "testing-strategy",
            "user-preferences",
            "coding-standards",
            "documentation-style",
            "memory-operating-model",
            "startup",
        ],
        memory_type="fact",
    )
    repository.create_memory(
        title="Second tagged fact",
        content="More tagged content.",
        workspace_ids=["workspace-a"],
        tags=["alpha", "beta", "manual-review"],
        memory_type="fact",
    )

    service = ManagementService(replace(runtime, workspace_id="workspace-a"), _controller())

    nerd_metrics = service.get_nerd_metrics(window_hours=24, bucket_minutes=60, now=100.0)

    assert is_provenance_process_tag("system1") is True
    assert is_provenance_process_tag("system1-appended") is True
    assert is_provenance_process_tag("auto-ingested") is True
    assert is_provenance_process_tag("auto-defragmented") is True
    assert is_provenance_process_tag("merged-by-deduplicator") is True
    assert is_provenance_process_tag("deduplicator-task-123") is True
    assert is_provenance_process_tag("planner-session") is True
    assert is_provenance_process_tag("code-session") is True
    assert is_provenance_process_tag("workflow") is True
    assert is_provenance_process_tag("testing-strategy") is True
    assert is_provenance_process_tag("user-preferences") is True
    assert is_provenance_process_tag("coding-standards") is True
    assert is_provenance_process_tag("documentation-style") is True
    assert is_provenance_process_tag("memory-operating-model") is True
    assert is_provenance_process_tag("startup") is True
    assert is_provenance_process_tag("alpha") is False

    assert [(item.key, item.count) for item in nerd_metrics.composition.by_content_tag] == [
        ("alpha", 2),
        ("beta", 1),
        ("manual-review", 1),
    ]
    assert [(item.key, item.count) for item in nerd_metrics.composition.by_provenance_tag] == [
        ("auto-defragmented", 1),
        ("auto-ingested", 1),
        ("code-session", 1),
        ("coding-standards", 1),
        ("deduplicator-task-123", 1),
        ("documentation-style", 1),
        ("memory-operating-model", 1),
        ("merged-by-deduplicator", 1),
        ("planner-session", 1),
        ("startup", 1),
        ("other", 5),
    ]
    assert [(item.key, item.count) for item in nerd_metrics.composition.by_tag] == [
        ("alpha", 2),
        ("auto-defragmented", 1),
        ("auto-ingested", 1),
        ("beta", 1),
        ("code-session", 1),
        ("coding-standards", 1),
        ("deduplicator-task-123", 1),
        ("documentation-style", 1),
        ("manual-review", 1),
        ("memory-operating-model", 1),
        ("other", 8),
    ]


def test_management_service_graph_topology_counts_cross_workspace_links(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runtime = _runtime(monkeypatch, tmp_path)
    repository = runtime.repository

    source = repository.create_memory(
        title="Workspace A dependency",
        content="Depends on a global/shared fact.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
    )
    target = repository.create_memory(
        title="Workspace B dependency target",
        content="Target memory in another workspace.",
        workspace_ids=["workspace-b"],
        memory_type="fact",
    )
    assert source is not None and target is not None
    repository.add_link(source.id, target.id, "DEPENDS_ON", "Cross-workspace dependency")

    scoped_a = ManagementService(replace(runtime, workspace_id="workspace-a"), _controller()).get_nerd_metrics(window_hours=24, bucket_minutes=60, now=100.0)
    scoped_b = ManagementService(replace(runtime, workspace_id="workspace-b"), _controller()).get_nerd_metrics(window_hours=24, bucket_minutes=60, now=100.0)
    global_metrics = ManagementService(replace(runtime, workspace_id=None), _controller()).get_nerd_metrics(window_hours=24, bucket_minutes=60, now=100.0)

    assert scoped_a.graph_topology.total_memories == 1
    assert scoped_a.graph_topology.total_links == 1
    assert scoped_a.graph_topology.average_degree == 1.0
    assert scoped_a.graph_topology.orphan_count == 0
    assert scoped_a.graph_topology.link_type_counts == {"DEPENDS_ON": 1}

    assert scoped_b.graph_topology.total_memories == 1
    assert scoped_b.graph_topology.total_links == 1
    assert scoped_b.graph_topology.average_degree == 1.0
    assert scoped_b.graph_topology.orphan_count == 0
    assert scoped_b.graph_topology.link_type_counts == {"DEPENDS_ON": 1}

    assert global_metrics.graph_topology.total_memories == 2
    assert global_metrics.graph_topology.total_links == 1
    assert global_metrics.graph_topology.average_degree == 1.0
    assert global_metrics.graph_topology.graph_supported_count == 1
    assert global_metrics.graph_topology.link_type_counts == {"DEPENDS_ON": 1}


def test_management_service_analytics_handles_zero_duration_rows_and_zero_window(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runtime = _runtime(monkeypatch, tmp_path)
    task_queue = runtime.task_queue

    completed = task_queue.enqueue(
        "memory-curator",
        task_id="analytics-completed",
        workspace_id="workspace-a",
        available_at=0.0,
    )
    retried = task_queue.enqueue(
        "memory-curator",
        task_id="analytics-retried",
        workspace_id="workspace-a",
        available_at=0.0,
    )
    assert task_queue.claim_next(now=100.0) is not None
    task_queue.complete(
        completed.id,
        completed_at=100.0,
        run_result={
            "merged": 2,
            "requested_strategy": "semantic",
            "strategy_used": "semantic",
            "candidate_count": 5,
            "lines_compressed": 7,
        },
    )
    assert task_queue.claim_next(now=101.0) is not None
    task_queue.fail(retried.id, "retry me", retry_delay_seconds=0.0, failed_at=101.0)
    claimed_retry = task_queue.claim_next(now=102.0)
    assert claimed_retry is not None
    task_queue.fail_permanently(claimed_retry.id, "boom", failed_at=102.0)

    executemany_postgres(
        runtime.db_manager,
        "INSERT INTO provider_usage (workspace_id, task_name, provider_key, provider_name, model_name, status, duration_seconds, created_at, error_text) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
        [
            ("workspace-a", "memory-curator", "gemini-cli", "Gemini CLI", "gemini-3-flash-preview", "success", 0.0, 100.0, None),
            ("workspace-a", "memory-curator", "gemini-cli", "Gemini CLI", "gemini-3-flash-preview", "error", 0.0, 101.0, "timeout"),
            ("workspace-b", "memory-curator", "copilot-mini", "Copilot CLI", "gpt-5-mini", "success", 0.9, 101.0, None),
        ],
    )

    service = ManagementService(replace(runtime, workspace_id="workspace-a"), _controller())

    nerd_metrics = service.get_nerd_metrics(window_hours=1, bucket_minutes=0, now=102.0)
    zero_window_metrics = service.get_nerd_metrics(window_hours=0, bucket_minutes=0, now=200.0)

    assert nerd_metrics.window_hours == 1
    assert nerd_metrics.bucket_minutes == 0
    assert len(nerd_metrics.agent_throughput) == 1
    assert nerd_metrics.agent_throughput[0].total_runs == 3
    assert nerd_metrics.agent_throughput[0].completed_runs == 1
    assert nerd_metrics.agent_throughput[0].failed_runs == 1
    assert nerd_metrics.agent_throughput[0].retry_runs == 1
    assert nerd_metrics.agent_throughput[0].avg_duration_seconds == 0.0
    assert len(nerd_metrics.provider_latency) == 1
    assert nerd_metrics.provider_latency[0].call_count == 2
    assert nerd_metrics.provider_latency[0].failure_count == 1
    assert nerd_metrics.provider_latency[0].avg_duration_seconds == 0.0
    assert nerd_metrics.provider_latency[0].p95_duration_seconds == 0.0
    assert [event.status for event in nerd_metrics.maintenance.events] == ["failed", "retry", "completed"]
    compaction_event = next(event for event in nerd_metrics.maintenance.events if event.task_name == "memory-curator" and event.status == "completed")
    assert compaction_event.strategy_used == "semantic"
    assert compaction_event.candidate_count == 5
    assert compaction_event.merged_count == 2
    assert compaction_event.lines_compressed == 7
    assert compaction_event.impact_summary == "merged=2, lines=7"
    compaction_family = next(item for item in nerd_metrics.maintenance_summary.by_family if item.key == "compaction")
    compaction_yield = next(item for item in nerd_metrics.maintenance_summary.by_agent if item.key == "memory-curator")
    assert compaction_family.total_runs == 3
    assert compaction_family.completed_runs == 1
    assert compaction_family.failed_runs == 1
    assert compaction_family.retry_runs == 1
    assert compaction_family.merged_count == 2
    assert compaction_family.delta_total == 2
    assert compaction_yield.family_key == "compaction"
    assert compaction_yield.delta_per_completed_run == 2.0
    assert compaction_yield.lines_per_completed_run == 7.0
    assert nerd_metrics.lifecycle_trends.status_events == []
    assert any(stat.key == "provider_failure_rate" and stat.value == 0.5 for stat in nerd_metrics.stats)
    assert any(alert.key == "provider_failure_rate" for alert in nerd_metrics.alerts)

    assert zero_window_metrics.agent_throughput == []
    assert zero_window_metrics.provider_latency == []
    assert zero_window_metrics.maintenance.events == []
    assert zero_window_metrics.lifecycle_trends.status_events == []
    assert zero_window_metrics.growth_dynamics.top_tag_trends == []
    assert zero_window_metrics.maintenance_summary.by_family == []
    assert any(stat.key == "runs_last_window" and stat.value == 0.0 for stat in zero_window_metrics.stats)
    assert any(stat.key == "provider_calls_last_window" and stat.value == 0.0 for stat in zero_window_metrics.stats)


def test_management_service_nerd_metrics_additive_trends_and_maintenance_summary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runtime = _runtime(monkeypatch, tmp_path)
    repository = runtime.repository
    task_queue = runtime.task_queue
    now = datetime(2026, 3, 19, 12, 0, tzinfo=UTC)

    alpha_memory = repository.create_memory(
        title="Alpha shared",
        content="alpha",
        workspace_ids=["workspace-a", "workspace-b"],
        tags=["alpha"],
        memory_type="fact",
        created_at=(now - timedelta(days=6)).isoformat(),
        updated_at=(now - timedelta(days=6)).isoformat(),
    )
    beta_memory = repository.create_memory(
        title="Beta",
        content="beta",
        workspace_ids=["workspace-a"],
        tags=["beta"],
        memory_type="fact",
        created_at=(now - timedelta(days=5)).isoformat(),
        updated_at=(now - timedelta(days=5)).isoformat(),
    )
    gamma_memory = repository.create_memory(
        title="Gamma",
        content="gamma",
        workspace_ids=["workspace-a"],
        tags=["gamma"],
        memory_type="fact",
        created_at=(now - timedelta(days=4)).isoformat(),
        updated_at=(now - timedelta(days=4)).isoformat(),
    )
    delta_memory = repository.create_memory(
        title="Delta",
        content="delta",
        workspace_ids=["workspace-a"],
        tags=["delta"],
        memory_type="fact",
        created_at=(now - timedelta(days=3)).isoformat(),
        updated_at=(now - timedelta(days=3)).isoformat(),
    )
    epsilon_memory = repository.create_memory(
        title="Epsilon",
        content="epsilon",
        workspace_ids=["workspace-a"],
        tags=["epsilon"],
        memory_type="fact",
        created_at=(now - timedelta(days=2)).isoformat(),
        updated_at=(now - timedelta(days=2)).isoformat(),
    )
    zeta_memory = repository.create_memory(
        title="Zeta",
        content="zeta",
        workspace_ids=["workspace-a"],
        tags=["zeta"],
        memory_type="fact",
        created_at=(now - timedelta(days=1)).isoformat(),
        updated_at=(now - timedelta(days=1)).isoformat(),
    )
    foreign_eta_memory = repository.create_memory(
        title="Foreign eta",
        content="eta",
        workspace_ids=["workspace-b"],
        tags=["eta"],
        memory_type="fact",
        created_at=(now - timedelta(hours=12)).isoformat(),
        updated_at=(now - timedelta(hours=12)).isoformat(),
    )
    assert alpha_memory is not None
    assert beta_memory is not None
    assert gamma_memory is not None
    assert delta_memory is not None
    assert epsilon_memory is not None
    assert zeta_memory is not None
    assert foreign_eta_memory is not None

    repository.record_access(
        alpha_memory.id,
        access_score=1.0,
        accessed_at=(now - timedelta(days=5, hours=20)).isoformat(),
        increment_read_count=False,
    )
    execute_postgres(
        runtime.db_manager,
        "UPDATE memories SET last_surfaced_at = %s WHERE id = %s",
        ((now - timedelta(days=5, hours=18)).isoformat(), beta_memory.id),
    )

    task_project = task_queue.enqueue(
        "project-manager",
        task_id="project-manager-summary-1",
        workspace_id="workspace-a",
        available_at=0.0,
    )
    task_fact = task_queue.enqueue(
        "fact-checker",
        task_id="fact-checker-summary-1",
        workspace_id="workspace-a",
        available_at=0.0,
    )
    task_dedup = task_queue.enqueue(
        "deduplicator",
        task_id="deduplicator-summary-1",
        workspace_id="workspace-a",
        available_at=0.0,
    )
    assert task_queue.claim_next(now=now.timestamp() - 300.0) is not None
    task_queue.complete(
        task_project.id,
        completed_at=(now - timedelta(days=3, hours=12)).timestamp(),
        run_result={"stale": 2, "updated": 2, "meaningful_actions": 2},
    )
    assert task_queue.claim_next(now=now.timestamp() - 200.0) is not None
    task_queue.complete(
        task_fact.id,
        completed_at=(now - timedelta(days=2, hours=12)).timestamp(),
        run_result={"degraded": 1},
    )
    assert task_queue.claim_next(now=now.timestamp() - 100.0) is not None
    task_queue.complete(
        task_dedup.id,
        completed_at=(now - timedelta(days=1, hours=12)).timestamp(),
        run_result={"merged": 3, "archived": 1, "lines_compressed": 9, "meaningful_actions": 4},
    )

    service = ManagementService(replace(runtime, workspace_id="workspace-a"), _controller())

    nerd_metrics = service.get_nerd_metrics(window_hours=24 * 7, bucket_minutes=24 * 60, now=now.timestamp())

    assert [series.key for series in nerd_metrics.lifecycle_trends.status_events] == ["stale", "degraded", "archived"]
    assert [bucket.count for bucket in nerd_metrics.lifecycle_trends.never_surfaced_backlog][-1] == 5
    assert [bucket.count for bucket in nerd_metrics.lifecycle_trends.cold_tail][-1] == 5

    assert [series.key for series in nerd_metrics.growth_dynamics.top_tag_trends] == [
        "alpha",
        "beta",
        "delta",
        "epsilon",
        "gamma",
        "other",
    ]
    assert [series.buckets[-1].count for series in nerd_metrics.growth_dynamics.top_tag_trends] == [1, 1, 1, 1, 1, 1]
    assert [series.key for series in nerd_metrics.growth_dynamics.workspace_contribution_share] == [
        "workspace-a",
        "workspace-b",
    ]
    assert [series.buckets[-1].count for series in nerd_metrics.growth_dynamics.workspace_contribution_share] == [6, 1]
    assert [series.buckets[-1].share for series in nerd_metrics.growth_dynamics.workspace_contribution_share] == [0.8571, 0.1429]

    organization_family = next(item for item in nerd_metrics.maintenance_summary.by_family if item.key == "organization")
    verification_family = next(item for item in nerd_metrics.maintenance_summary.by_family if item.key == "verification")
    compaction_family = next(item for item in nerd_metrics.maintenance_summary.by_family if item.key == "compaction")
    assert organization_family.task_names == ["project-manager"]
    assert organization_family.updated_count == 2
    assert organization_family.delta_total == 2
    assert verification_family.degraded_count == 1
    assert verification_family.delta_total == 1
    assert compaction_family.merged_count == 3
    assert compaction_family.archived_count == 1
    assert compaction_family.lines_compressed == 9
    assert compaction_family.delta_total == 4

    deduplicator_yield = next(item for item in nerd_metrics.maintenance_summary.by_agent if item.key == "deduplicator")
    assert deduplicator_yield.family_key == "compaction"
    assert deduplicator_yield.meaningful_actions == 4
    assert deduplicator_yield.delta_per_completed_run == 4.0
    assert deduplicator_yield.lines_per_completed_run == 9.0

    compaction_series = next(item for item in nerd_metrics.maintenance_summary.family_delta_series if item.key == "compaction")
    assert compaction_series.task_names == ["deduplicator"]
    assert sum(bucket.merged_count for bucket in compaction_series.buckets) == 3
    assert sum(bucket.archived_count for bucket in compaction_series.buckets) == 1


def test_management_service_nerd_metrics_surface_memory_quality_signals(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runtime = _runtime(monkeypatch, tmp_path)
    repository = runtime.repository
    now = time.time() + 60.0

    repository.create_memory(
        title="task_complete: deduplicator-1",
        content="Operational closeout should not live here.",
        workspace_ids=["workspace-a"],
        memory_type="fact",
        summary="Concrete summary.",
    )
    repository.create_memory(
        title="Broad observation",
        content="Short but durable note.",
        workspace_ids=["workspace-a"],
        memory_type="observation",
        summary="Covers several related findings.",
    )
    repository.create_memory(
        title="Oversized durable memory",
        content="x" * 4_200,
        workspace_ids=["workspace-a"],
        memory_type="fact",
        summary="Detailed but concrete summary.",
        tags=["durable"],
        metadata={"split_from_memory_id": "source-1", "split_group_id": "split-1"},
    )

    service = ManagementService(replace(runtime, workspace_id="workspace-a"), _controller())

    nerd_metrics = service.get_nerd_metrics(window_hours=24, bucket_minutes=60, now=now)
    stats = {stat.key: stat.value for stat in nerd_metrics.stats}
    alerts = {alert.key: alert for alert in nerd_metrics.alerts}

    assert stats["trace_like_memory_count"] == 1.0
    assert stats["generic_summary_count"] == 1.0
    assert stats["untagged_observation_count"] == 1.0
    assert stats["untagged_observation_rate"] == 1.0
    assert stats["oversized_memory_count"] == 1.0

    quality_signal_keys = [series.key for series in nerd_metrics.lifecycle_trends.quality_signals]
    assert quality_signal_keys == [
        "trace_like_memory_count",
        "generic_summary_count",
        "untagged_observation_count",
        "oversized_memory_count",
    ]
    assert [series.buckets[-1].count for series in nerd_metrics.lifecycle_trends.quality_signals] == [1, 1, 1, 1]

    drilldown_counts = {signal.key: signal.count for signal in nerd_metrics.quality_drilldown.signals}
    assert drilldown_counts == {
        "trace_like_memory_count": 1,
        "generic_summary_count": 1,
        "untagged_observation_count": 1,
        "oversized_memory_count": 1,
    }
    trace_like_records = next(signal.records for signal in nerd_metrics.quality_drilldown.signals if signal.key == "trace_like_memory_count")
    assert trace_like_records[0].title == "task_complete: deduplicator-1"
    oversized_records = next(signal.records for signal in nerd_metrics.quality_drilldown.signals if signal.key == "oversized_memory_count")
    assert oversized_records[0].tags == ["durable"]

    remediation_stats = {stat.key: stat.value for stat in nerd_metrics.quality_remediation.stats}
    assert remediation_stats == {
        "tagged_observation_count": 0.0,
        "concrete_summary_count": 2.0,
        "split_lineage_count": 1.0,
    }
    remediation_activity = {
        series.key: sum(bucket.count for bucket in series.buckets)
        for series in nerd_metrics.quality_remediation.activity
    }
    assert remediation_activity == {
        "concrete_summary_updates": 2,
        "split_lineage_updates": 1,
    }

    assert alerts["trace_like_memory_count"].severity == "warning"
    assert alerts["untagged_observation_rate"].severity == "warning"
    assert alerts["generic_summary_count"].severity == "info"
    assert alerts["oversized_memory_count"].severity == "info"
