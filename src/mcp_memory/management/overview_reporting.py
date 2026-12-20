from __future__ import annotations

from dataclasses import asdict

from mcp_memory.config import ModelPrice
from mcp_memory.core.ports.tasks import TaskReportingPort
from mcp_memory.core.task_handlers import TRIGGERABLE_BACKGROUND_TASK_NAMES
from mcp_memory.management.agent_run_reporting import build_agent_runs, build_recent_agent_runs
from mcp_memory.management.health_reporting import (
    build_embedding_status,
    build_execution_attempt_health,
    build_search_health,
)
from mcp_memory.management.models import (
    CacheHealthPayload,
    EmbeddingIntegrityEventSummaryPayload,
    JournalSummary,
    MemoryMetricsPayload,
    OverviewCounts,
    OverviewPayload,
    ProviderUsagePayload,
    RuntimeLogPayload,
    StorageSummary,
    TaskStatusSummary,
    TokenUsageSummaryPayload,
)
from mcp_memory.management.reporting_rows import (
    MemoryMetricsRow,
    PendingJournalMetricsRow,
    build_queue_diagnostics,
    fetch_memory_count_rows,
    fetch_memory_metrics_row,
    fetch_pending_journal_metrics_row,
    fetch_task_count_rows,
)
from mcp_memory.management.usage_cost import estimate_usage_cost
from mcp_memory.serialization import compact_memory_record_payload, task_payload


def build_memory_counts(db_manager, workspace_id: str | None) -> tuple[dict[str, int], dict[str, int], int]:
    rows = fetch_memory_count_rows(db_manager, workspace_id)
    by_type: dict[str, int] = {}
    by_status: dict[str, int] = {}
    total = 0
    for row in rows:
        count = row.count
        total += count
        by_type[row.memory_type] = by_type.get(row.memory_type, 0) + count
        by_status[row.status] = by_status.get(row.status, 0) + count
    return by_type, by_status, total


def build_task_counts(db_manager, workspace_id: str | None) -> dict[str, int]:
    rows = fetch_task_count_rows(db_manager, workspace_id)
    return {row.status: row.count for row in rows}


def build_memory_metrics(
    db_manager,
    workspace_id: str | None,
    task_queue: TaskReportingPort,
) -> MemoryMetricsPayload:
    if db_manager is None:
        return MemoryMetricsPayload(
            total_memories=0,
            total_memory_lines=0,
            total_summary_lines=0,
            total_lines_compressed=0,
            thought_buffer_entries=0,
            thought_buffer_lines=0,
        )

    memory_row = fetch_memory_metrics_row(db_manager, workspace_id) or MemoryMetricsRow()
    journal_row = fetch_pending_journal_metrics_row(db_manager, workspace_id) or PendingJournalMetricsRow()

    total_lines_compressed = sum(
        max(agent_run.total_lines_compressed, 0)
        for agent_run in task_queue.summarize_task_runs(
            list(TRIGGERABLE_BACKGROUND_TASK_NAMES),
            workspace_id=workspace_id,
        )
    )
    return MemoryMetricsPayload(
        total_memories=memory_row.total_memories,
        total_memory_lines=memory_row.total_memory_lines,
        total_summary_lines=memory_row.total_summary_lines,
        total_lines_compressed=total_lines_compressed,
        thought_buffer_entries=journal_row.thought_buffer_entries,
        thought_buffer_lines=journal_row.thought_buffer_lines,
    )


def build_provider_usage(
    provider_usage_repo,
    workspace_id: str | None,
    model_prices: dict[str, ModelPrice],
    *,
    now: float | None = None,
) -> list[ProviderUsagePayload]:
    return [
        ProviderUsagePayload(
            **asdict(summary),
            cost_last_hour=estimate_usage_cost(
                model_prices,
                model_name=summary.model_name,
                input_tokens=summary.input_tokens_last_hour,
                cached_input_tokens=summary.cached_input_tokens_last_hour,
                cache_write_tokens=summary.cache_write_tokens_last_hour,
                output_tokens=summary.output_tokens_last_hour,
            ),
            cost_last_day=estimate_usage_cost(
                model_prices,
                model_name=summary.model_name,
                input_tokens=summary.input_tokens_last_day,
                cached_input_tokens=summary.cached_input_tokens_last_day,
                cache_write_tokens=summary.cache_write_tokens_last_day,
                output_tokens=summary.output_tokens_last_day,
            ),
        )
        for summary in provider_usage_repo.summarize_usage(workspace_id=workspace_id, now=now)
    ]


def build_token_usage_summary(provider_usage: list[ProviderUsagePayload]) -> TokenUsageSummaryPayload:
    cost_last_hour, cost_last_day, unpriced_calls_last_day = build_cost_totals(provider_usage)
    source_values = {row.token_usage_source for row in provider_usage if row.token_usage_source}
    return TokenUsageSummaryPayload(
        provider_calls_last_hour=sum(row.calls_last_hour for row in provider_usage),
        provider_calls_last_day=sum(row.calls_last_day for row in provider_usage),
        input_tokens_last_hour=sum(row.input_tokens_last_hour for row in provider_usage),
        input_tokens_last_day=sum(row.input_tokens_last_day for row in provider_usage),
        output_tokens_last_hour=sum(row.output_tokens_last_hour for row in provider_usage),
        output_tokens_last_day=sum(row.output_tokens_last_day for row in provider_usage),
        cached_input_tokens_last_hour=sum(row.cached_input_tokens_last_hour for row in provider_usage),
        cached_input_tokens_last_day=sum(row.cached_input_tokens_last_day for row in provider_usage),
        cache_write_tokens_last_hour=sum(row.cache_write_tokens_last_hour for row in provider_usage),
        cache_write_tokens_last_day=sum(row.cache_write_tokens_last_day for row in provider_usage),
        reasoning_tokens_last_hour=sum(row.reasoning_tokens_last_hour for row in provider_usage),
        reasoning_tokens_last_day=sum(row.reasoning_tokens_last_day for row in provider_usage),
        total_tokens_last_hour=sum(row.total_tokens_last_hour for row in provider_usage),
        total_tokens_last_day=sum(row.total_tokens_last_day for row in provider_usage),
        token_usage_source=next(iter(source_values)) if len(source_values) == 1 else ("mixed" if source_values else None),
        cost_last_hour=cost_last_hour,
        cost_last_day=cost_last_day,
        unpriced_calls_last_day=unpriced_calls_last_day,
    )


def build_cost_totals(provider_usage: list[ProviderUsagePayload]) -> tuple[float, float, int]:
    return (
        sum(row.cost_last_hour or 0.0 for row in provider_usage),
        sum(row.cost_last_day or 0.0 for row in provider_usage),
        sum(row.calls_last_day for row in provider_usage if row.cost_last_day is None),
    )


def build_overview(
    *,
    memory_queries,
    repository,
    task_queue: TaskReportingPort,
    runtime_info,
    db_manager,
    provider_usage_repo,
    runtime_logs_repo,
    embedder,
    storage_backend: str | None,
    vector_store,
    relational_search,
    cache: CacheHealthPayload,
    model_prices: dict[str, ModelPrice],
    embedding_integrity_summary: EmbeddingIntegrityEventSummaryPayload | None = None,
    search_diagnostics: dict[str, object] | None = None,
    recent_limit: int = 10,
    failed_limit: int = 10,
) -> OverviewPayload:
    records = [] if memory_queries is None else memory_queries.list_memories(
        workspace_id=None,
        limit=recent_limit,
    )
    top_read_records = [] if repository is None else repository.list_most_read_memories(
        workspace_id=None,
        limit=10,
    )
    by_type, by_status, total_memories = build_memory_counts(db_manager, None)
    recent_records = [compact_memory_record_payload(record) for record in records]
    top_read_payloads = [compact_memory_record_payload(record) for record in top_read_records]
    top_read_active_payloads = [payload for payload in top_read_payloads if payload.status == "active"]
    task_counts = build_task_counts(db_manager, None)
    failed_tasks = [
        task_payload(task)
        for task in task_queue.list_tasks(
            status="failed",
            workspace_id=None,
            limit=failed_limit,
        )
    ]
    sqlite_bytes = 0
    sqlite_path = runtime_info.db_path
    if sqlite_path is not None and sqlite_path.exists():
        sqlite_bytes = sqlite_path.stat().st_size

    memory_metrics = build_memory_metrics(db_manager, None, task_queue)
    provider_usage = build_provider_usage(provider_usage_repo, None, model_prices)
    token_usage = build_token_usage_summary(provider_usage)
    agent_runs = build_agent_runs(task_queue, None)
    recent_agent_runs = build_recent_agent_runs(db_manager, None, limit=20)
    recent_logs = [
        RuntimeLogPayload(
            id=record.id,
            created_at=record.created_at,
            level=record.level,
            logger_name=record.logger_name,
            source=record.source,
            message=record.message,
            data=record.data,
        )
        for record in runtime_logs_repo.list_logs(workspace_id=None, limit=10)
    ]

    return OverviewPayload(
        memories=OverviewCounts(total=total_memories, by_type=by_type, by_status=by_status),
        embeddings=build_embedding_status(
            embedder,
            storage_backend=storage_backend,
            vector_store=vector_store,
            integrity_event_summary=embedding_integrity_summary,
        ),
        search=build_search_health(
            relational_search,
            search_diagnostics=search_diagnostics,
        ),
        cache=cache,
        execution_attempts=build_execution_attempt_health(db_manager),
        memory_metrics=memory_metrics,
        token_usage=token_usage,
        queue_diagnostics=build_queue_diagnostics(task_queue, None),
        agent_runs=agent_runs,
        provider_usage=provider_usage,
        recent_agent_runs=recent_agent_runs,
        recent_logs=recent_logs,
        recent_memories=recent_records,
        top_read_memories=top_read_payloads,
        top_read_memories_active=top_read_active_payloads,
        tasks=TaskStatusSummary(
            by_status=task_counts,
            failed_count=task_counts.get("failed", 0),
        ),
        failed_tasks=failed_tasks,
        journal=JournalSummary(pending_count=memory_metrics.thought_buffer_entries),
        storage=StorageSummary(
            sqlite_bytes=sqlite_bytes,
            sqlite_path=str(sqlite_path) if sqlite_path is not None else None,
        ),
    )
