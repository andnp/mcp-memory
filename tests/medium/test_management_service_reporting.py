from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from mcp_memory.daemon_ports import ManagementControllerPort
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
