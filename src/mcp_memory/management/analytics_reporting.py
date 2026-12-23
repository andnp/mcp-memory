from __future__ import annotations

import time
from collections import Counter

from mcp_memory.management.analytics_curation import build_curation_metrics
from mcp_memory.management.analytics_quality import build_quality_drilldown
from mcp_memory.management.analytics_retrieval import build_retrieval_analytics
from mcp_memory.management.models import (
    NerdCompositionPayload,
    NerdCountBucketPayload,
    NerdMetricsPayload,
)
from mcp_memory.management.reporting_rows import (
    list_memory_tool_event_rows_since,
    list_scoped_memory_rows,
)
from mcp_memory.utils.sql_portable_runner import ManagementQueryAdapter


def build_nerd_metrics(
    *,
    db_manager,
    workspace_id: str | None,
    config,
    window_hours: int = 24,
    bucket_minutes: int = 60,
    now: float | None = None,
    query_adapter: ManagementQueryAdapter | None = None,
) -> NerdMetricsPayload:
    generated_at = time.time() if now is None else now
    bucket_seconds = max(bucket_minutes * 60, 60)
    cutoff = generated_at - (window_hours * 3600)

    if db_manager is None:
        return NerdMetricsPayload(
            generated_at=generated_at,
            window_hours=window_hours,
            bucket_minutes=bucket_minutes,
        )

    memory_rows = list_scoped_memory_rows(db_manager, workspace_id, query_adapter=query_adapter)
    retrieval_rows = list_memory_tool_event_rows_since(
        db_manager,
        cutoff=cutoff,
        workspace_id=workspace_id,
        query_adapter=query_adapter,
    )
    composition = build_composition(memory_rows)
    quality_drilldown = build_quality_drilldown(memory_rows)
    retrieval = build_retrieval_analytics(
        memory_rows,
        retrieval_rows=retrieval_rows,
        cutoff=cutoff,
        generated_at=generated_at,
        bucket_seconds=bucket_seconds,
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
        retrieval=retrieval,
        curation=curation,
    )


def build_composition(memory_rows) -> NerdCompositionPayload:
    if not memory_rows:
        return NerdCompositionPayload()

    workspace_counts: Counter[str] = Counter()
    for row in memory_rows:
        workspace_counts.update(row.workspace_ids)

    return NerdCompositionPayload(by_workspace=_count_buckets(workspace_counts))


def _count_buckets(counts: Counter[str]) -> list[NerdCountBucketPayload]:
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [NerdCountBucketPayload(key=key, label=key, count=count) for key, count in ordered]

