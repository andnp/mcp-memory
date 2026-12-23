from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from statistics import median

from mcp_memory.config import ModelPrice
from mcp_memory.core.ports import SearchHealthPort
from mcp_memory.core.ports.tasks import TaskReportingPort
from mcp_memory.management.analytics_curation import build_curation_metrics
from mcp_memory.management.analytics_quality import (
    build_quality_drilldown,
    build_quality_remediation,
)
from mcp_memory.management.analytics_retrieval import build_retrieval_analytics
from mcp_memory.management.health_reporting import build_search_health
from mcp_memory.management.models import (
    GraphTopologyPayload,
    MemoryLifecyclePayload,
    NerdCompositionPayload,
    NerdCountBucketPayload,
    NerdMetricsPayload,
    QueueDiagnosticPayload,
    QueueSnapshotPayload,
    SearchQualityPayload,
)
from mcp_memory.management.reporting_rows import (
    MaintenanceTaskRunRow,
    MemoryToolEventRow,
    ProviderPolicyEventRow,
    ProviderUsageRow,
    RuntimeLogRow,
    ScopedMemoryRow,
    TaskRunRow,
    build_queue_diagnostics,
    list_maintenance_task_run_rows_since,
    list_memory_tool_event_rows_since,
    list_provider_policy_event_rows_since,
    list_provider_usage_rows_since,
    list_runtime_log_rows_since,
    list_scoped_link_rows,
    list_scoped_memory_rows,
    list_task_run_rows_since,
)
from mcp_memory.utils.sql_portable_runner import ManagementQueryAdapter


@dataclass(frozen=True)
class NerdMetricsReadModel:
    generated_at: float
    cutoff: float
    bucket_seconds: int
    task_rows: list[TaskRunRow] = field(default_factory=list)
    maintenance_rows: list[MaintenanceTaskRunRow] = field(default_factory=list)
    provider_rows: list[ProviderUsageRow] = field(default_factory=list)
    provider_policy_event_rows: list[ProviderPolicyEventRow] = field(default_factory=list)
    provider_policy_log_rows: list[RuntimeLogRow] = field(default_factory=list)
    memory_rows: list[ScopedMemoryRow] = field(default_factory=list)
    retrieval_rows: list[MemoryToolEventRow] = field(default_factory=list)
    queue_rows: list[QueueDiagnosticPayload] = field(default_factory=list)


def load_nerd_metrics_read_model(
    *,
    db_manager,
    workspace_id: str | None,
    task_queue: TaskReportingPort | None,
    window_hours: int = 24,
    bucket_minutes: int = 60,
    now: float | None = None,
    query_adapter: ManagementQueryAdapter | None = None,
) -> NerdMetricsReadModel:
    generated_at = time.time() if now is None else now
    bucket_seconds = max(bucket_minutes * 60, 60)
    cutoff = generated_at - (window_hours * 3600)

    if db_manager is None:
        return NerdMetricsReadModel(
            generated_at=generated_at,
            cutoff=cutoff,
            bucket_seconds=bucket_seconds,
        )

    return NerdMetricsReadModel(
        generated_at=generated_at,
        cutoff=cutoff,
        bucket_seconds=bucket_seconds,
        task_rows=list_task_run_rows_since(db_manager, cutoff=cutoff, workspace_id=workspace_id, query_adapter=query_adapter),
        maintenance_rows=list_maintenance_task_run_rows_since(db_manager, cutoff=cutoff, workspace_id=workspace_id, query_adapter=query_adapter),
        provider_rows=list_provider_usage_rows_since(db_manager, cutoff=cutoff, workspace_id=workspace_id, query_adapter=query_adapter),
        provider_policy_event_rows=list_provider_policy_event_rows_since(
            db_manager,
            cutoff=cutoff,
            workspace_id=workspace_id,
            query_adapter=query_adapter,
        ),
        provider_policy_log_rows=list_runtime_log_rows_since(
            db_manager,
            cutoff=cutoff,
            workspace_id=workspace_id,
            logger_name="mcp_memory.core.provider_policy",
            level="WARNING",
            query_adapter=query_adapter,
        ),
        memory_rows=list_scoped_memory_rows(db_manager, workspace_id, query_adapter=query_adapter),
        retrieval_rows=list_memory_tool_event_rows_since(db_manager, cutoff=cutoff, workspace_id=workspace_id, query_adapter=query_adapter),
        queue_rows=[]
        if task_queue is None
        else build_queue_diagnostics(task_queue, workspace_id, limit=200, now=generated_at),
    )

_TAG_LIMIT = 10
_PROVENANCE_TAG_PREFIXES: tuple[str, ...] = (
    "system1",
    "auto-",
    "merged-by-",
    "deduplicator-task-",
)
_PROVENANCE_TAG_SUFFIXES: tuple[str, ...] = (
    "-session",
    "-process",
)
_PROVENANCE_PROCESS_TAGS: frozenset[str] = frozenset(
    {
        "workflow",
        "testing-strategy",
        "user-preferences",
        "coding-standards",
        "documentation-style",
        "memory-operating-model",
        "startup",
    }
)


def build_nerd_metrics(
    *,
    db_manager,
    workspace_id: str | None,
    task_queue: TaskReportingPort | None,
    provider_usage_repo,
    model_prices: dict[str, ModelPrice],
    config,
    ai_json_provider,
    ai_provider_registry,
    relational_search,
    search_health: SearchHealthPort | None = None,
    window_hours: int = 24,
    bucket_minutes: int = 60,
    now: float | None = None,
    query_adapter: ManagementQueryAdapter | None = None,
) -> NerdMetricsPayload:
    read_model = load_nerd_metrics_read_model(
        db_manager=db_manager,
        workspace_id=workspace_id,
        task_queue=task_queue,
        window_hours=window_hours,
        bucket_minutes=bucket_minutes,
        now=now,
        query_adapter=query_adapter,
    )
    generated_at = read_model.generated_at
    cutoff = read_model.cutoff
    bucket_seconds = read_model.bucket_seconds

    if db_manager is None:
        return NerdMetricsPayload(
            generated_at=generated_at,
            window_hours=window_hours,
            bucket_minutes=bucket_minutes,
        )

    memory_rows = read_model.memory_rows
    retrieval_rows = read_model.retrieval_rows
    queue_rows = read_model.queue_rows
    runnable_queue_rows = [row for row in queue_rows if row.pending_state == "runnable"]
    queue_snapshot = QueueSnapshotPayload(
        runnable_count=len(runnable_queue_rows),
        scheduled_count=sum(1 for row in queue_rows if row.pending_state == "scheduled"),
        oldest_age_seconds=round(max((row.age_seconds for row in runnable_queue_rows), default=0.0), 4),
    )
    graph_topology = build_graph_topology(
        db_manager,
        workspace_id,
        memory_rows=memory_rows,
        query_adapter=query_adapter,
    )
    memory_lifecycle = build_memory_lifecycle(db_manager, workspace_id, memory_rows=memory_rows)
    composition = build_composition(memory_rows)
    quality_drilldown = build_quality_drilldown(memory_rows)
    quality_remediation = build_quality_remediation(
        memory_rows,
        cutoff=cutoff,
        generated_at=generated_at,
        bucket_seconds=bucket_seconds,
    )
    retrieval = build_retrieval_analytics(
        memory_rows,
        retrieval_rows=retrieval_rows,
        cutoff=cutoff,
        generated_at=generated_at,
        bucket_seconds=bucket_seconds,
    )
    search_quality = build_search_quality(
        search_health=build_search_health(relational_search, search_health=search_health),
        graph_topology=graph_topology,
        memory_lifecycle=memory_lifecycle,
    )
    curation = build_curation_metrics(
        db_manager,
        config=config,
        window_hours=window_hours,
        now=generated_at,
        query_adapter=query_adapter,
    )

    return NerdMetricsPayload(
        generated_at=generated_at,
        window_hours=window_hours,
        bucket_minutes=bucket_minutes,
        composition=composition,
        quality_drilldown=quality_drilldown,
        quality_remediation=quality_remediation,
        retrieval=retrieval,
        queue_snapshot=queue_snapshot,
        graph_topology=graph_topology,
        memory_lifecycle=memory_lifecycle,
        search_quality=search_quality,
        curation=curation,
    )


def build_graph_topology(
    db_manager,
    workspace_id: str | None,
    *,
    memory_rows=None,
    query_adapter: ManagementQueryAdapter | None = None,
) -> GraphTopologyPayload:
    if memory_rows is None:
        memory_rows = list_scoped_memory_rows(db_manager, workspace_id, query_adapter=query_adapter)
    memory_ids = {row.id for row in memory_rows}
    if not memory_ids:
        return GraphTopologyPayload()

    link_rows = list_scoped_link_rows(db_manager, workspace_id, memory_ids, query_adapter=query_adapter)
    degree_by_memory = dict.fromkeys(memory_ids, 0)
    support_by_memory: set[str] = set()
    link_type_counts: dict[str, int] = {}

    for row in link_rows:
        link_type = row.link_type
        link_type_counts[link_type] = link_type_counts.get(link_type, 0) + 1
        source_id = row.source_id
        target_id = row.target_id
        if source_id in degree_by_memory:
            degree_by_memory[source_id] += 1
        if target_id in degree_by_memory:
            degree_by_memory[target_id] += 1
            if link_type in {"DEPENDS_ON", "AMENDS"}:
                support_by_memory.add(target_id)

    total_memories = len(memory_ids)
    orphan_count = sum(1 for degree in degree_by_memory.values() if degree == 0)
    total_links = len(link_rows)
    average_degree = sum(degree_by_memory.values()) / total_memories
    return GraphTopologyPayload(
        total_memories=total_memories,
        total_links=total_links,
        average_degree=round(average_degree, 4),
        orphan_count=orphan_count,
        orphan_rate=round(orphan_count / total_memories, 4),
        graph_supported_count=len(support_by_memory),
        graph_supported_rate=round(len(support_by_memory) / total_memories, 4),
        link_type_counts=link_type_counts,
    )


def build_memory_lifecycle(db_manager, workspace_id: str | None, *, memory_rows=None) -> MemoryLifecyclePayload:
    if memory_rows is None:
        memory_rows = list_scoped_memory_rows(db_manager, workspace_id)
    if not memory_rows:
        return MemoryLifecyclePayload()

    by_status: dict[str, int] = {}
    by_type: dict[str, int] = {}
    content_sizes: list[int] = []
    cold_memory_count = 0
    never_surfaced_count = 0
    stale_count = 0
    degraded_count = 0

    for row in memory_rows:
        status = row.status
        memory_type = row.memory_type
        by_status[status] = by_status.get(status, 0) + 1
        by_type[memory_type] = by_type.get(memory_type, 0) + 1

        content_size = row.content_bytes
        content_sizes.append(content_size)
        if row.last_accessed_at is None:
            cold_memory_count += 1
        if row.last_surfaced_at is None:
            never_surfaced_count += 1
        if status == "stale":
            stale_count += 1
        if status == "degraded":
            degraded_count += 1

    total_memories = len(memory_rows)
    return MemoryLifecyclePayload(
        by_status=by_status,
        by_type=by_type,
        total_content_bytes=sum(content_sizes),
        median_content_bytes=round(float(median(content_sizes)), 4) if content_sizes else 0.0,
        cold_memory_count=cold_memory_count,
        cold_memory_rate=round(cold_memory_count / total_memories, 4),
        never_surfaced_count=never_surfaced_count,
        stale_count=stale_count,
        degraded_count=degraded_count,
    )


def build_composition(memory_rows) -> NerdCompositionPayload:
    if not memory_rows:
        return NerdCompositionPayload()

    workspace_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    content_tag_counts: Counter[str] = Counter()
    provenance_tag_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()

    for row in memory_rows:
        type_counts[row.memory_type] += 1
        status_counts[row.status] += 1
        workspace_counts.update(row.workspace_ids)
        tags = row.tags
        tag_counts.update(tags)
        for tag in tags:
            if is_provenance_process_tag(tag):
                provenance_tag_counts[tag] += 1
            else:
                content_tag_counts[tag] += 1

    return NerdCompositionPayload(
        by_workspace=_count_buckets(workspace_counts),
        by_tag=_count_buckets(tag_counts, limit=_TAG_LIMIT, other_key="other", other_label="Other"),
        by_content_tag=_count_buckets(content_tag_counts, limit=_TAG_LIMIT, other_key="other", other_label="Other"),
        by_provenance_tag=_count_buckets(
            provenance_tag_counts,
            limit=_TAG_LIMIT,
            other_key="other",
            other_label="Other",
        ),
        by_type=_count_buckets(type_counts),
        by_status=_count_buckets(status_counts),
    )


def build_search_quality(*, search_health, graph_topology: GraphTopologyPayload, memory_lifecycle: MemoryLifecyclePayload) -> SearchQualityPayload:
    return SearchQualityPayload(
        semantic_enabled=search_health.semantic_enabled,
        degraded=search_health.degraded,
        fallback_count=search_health.fallback_count,
        rebuild_count=search_health.rebuild_count,
        graph_supported_count=graph_topology.graph_supported_count,
        graph_supported_rate=graph_topology.graph_supported_rate,
        never_surfaced_count=memory_lifecycle.never_surfaced_count,
        last_error=search_health.last_error,
    )


def is_provenance_process_tag(tag: str) -> bool:
    normalized = tag.strip().lower()
    if not normalized:
        return False
    return (
        normalized in _PROVENANCE_PROCESS_TAGS
        or normalized.startswith(_PROVENANCE_TAG_PREFIXES)
        or normalized.endswith(_PROVENANCE_TAG_SUFFIXES)
    )


def _count_buckets(
    counts: Counter[str],
    *,
    limit: int | None = None,
    other_key: str | None = None,
    other_label: str | None = None,
) -> list[NerdCountBucketPayload]:
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    if limit is not None and len(ordered) > limit:
        kept = ordered[:limit]
        other_count = sum(count for _, count in ordered[limit:])
        ordered = kept
        if other_count > 0 and other_key is not None and other_label is not None:
            return [
                *[NerdCountBucketPayload(key=key, label=key, count=count) for key, count in ordered],
                NerdCountBucketPayload(key=other_key, label=other_label, count=other_count),
            ]
    return [NerdCountBucketPayload(key=key, label=key, count=count) for key, count in ordered]


def _prefer_nonzero_int(primary: int | None, fallback: int | None) -> int | None:
    if primary is not None and primary > 0:
        return primary
    if fallback is not None and fallback > 0:
        return fallback
    return primary if primary is not None else fallback
