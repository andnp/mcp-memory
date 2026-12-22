from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, cast

from mcp_memory.context import (
    BackgroundTaskBootstrapContext,
    BackgroundTaskCapabilities,
    ProviderCapabilities,
    ProviderSelectionContext,
    TaskQueueProtocol,
    TaskRuntimeCapabilities,
    TaskRuntimeContext,
)
from mcp_memory.core.curation_reconciliation import CurationReconciler
from mcp_memory.core.maintenance_idle import drain_legacy_cleanup_tasks, ensure_recurring_task_scheduled
from mcp_memory.core.ports.curation import CurationRepository
from mcp_memory.core.ports.maintenance import MaintenanceReadRepositoryLike
from mcp_memory.core.ports.tasks import TaskRecord
from mcp_memory.core.provider_policy import ProviderSelectionInputs, select_provider_for_inputs
from mcp_memory.core.system1_scheduling import schedule_system1_ingest
from mcp_memory.core.task_handlers import (
    AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS,
    CURATOR_TASK_NAME,
    DEDUPLICATOR_TASK_NAME,
    EMBEDDING_REPAIR_TASK_NAME,
    FACT_CHECKER_TASK_NAME,
    PROJECT_MANAGER_TASK_NAME,
    SUMMARIZE_MEMORY_TASK_NAME,
    SWEEPER_TASK_NAME,
    SYSTEM1_INGEST_TASK_NAME,
    handle_deduplicator_task,
    handle_embedding_repair_task,
    handle_fact_checker_task,
    handle_ingest_system1_task,
    handle_memory_curator_task,
    handle_project_manager_task,
    handle_summarize_memory_task,
    handle_sweeper_task,
)
from mcp_memory.core.task_policy import DEFAULT_AGENTIC_TASK_NAMES
from mcp_memory.core.task_worker import RuntimeTaskWorker

logger = logging.getLogger(__name__)

AGENTIC_TASK_NAMES = set(DEFAULT_AGENTIC_TASK_NAMES)
DEFAULT_RUNTIME_TASK_RETRY_DELAY_SECONDS = 300.0


def build_runtime_task_worker(
    ctx: TaskRuntimeCapabilities | TaskRuntimeContext,
    provider: Any = None,
) -> RuntimeTaskWorker:
    capabilities = (
        ctx
        if isinstance(ctx, TaskRuntimeCapabilities)
        else TaskRuntimeCapabilities.from_context(ctx)
    )
    runtime_context = capabilities.as_context()
    provider_selection_inputs = _provider_selection_inputs_from_context(capabilities.provider)
    active_json_provider = (
        provider
        if provider is not None
        else capabilities.provider.ai_json_provider
    )
    active_agentic_provider = capabilities.provider.ai_agent_provider
    handlers = build_default_task_handlers(active_json_provider, active_agentic_provider, provider_selection_inputs=provider_selection_inputs)
    expected_handlers = {
        SYSTEM1_INGEST_TASK_NAME,
        SUMMARIZE_MEMORY_TASK_NAME,
        EMBEDDING_REPAIR_TASK_NAME,
        DEDUPLICATOR_TASK_NAME,
        CURATOR_TASK_NAME,
        PROJECT_MANAGER_TASK_NAME,
        FACT_CHECKER_TASK_NAME,
        SWEEPER_TASK_NAME,
    }
    missing_handlers = sorted(expected_handlers - set(handlers))
    if missing_handlers:
        logger.error(
            "Runtime task worker initialized with incomplete handler registry",
            extra={"missing_handlers": missing_handlers, "handler_names": sorted(handlers)},
        )
    else:
        logger.info(
            "Runtime task worker handler registry ready",
            extra={"handler_names": sorted(handlers), "handler_count": len(handlers)},
        )
    curation_store = cast(CurationRepository | None, capabilities.mutation.curation)
    maintenance_reads = _maintenance_reads_for_reconciliation(capabilities)
    task_queue = cast(TaskQueueProtocol | None, capabilities.mutation.task_queue)
    return RuntimeTaskWorker(
        runtime_context,
        handlers=handlers,
        handler_factory=lambda: build_default_task_handlers(active_json_provider, active_agentic_provider, provider_selection_inputs=provider_selection_inputs),
        poll_interval_seconds=0.05,
        retry_delay_seconds=DEFAULT_RUNTIME_TASK_RETRY_DELAY_SECONDS,
        curation_reconciler=(
            CurationReconciler(
                curation_store,
                maintenance_reads,
                task_queue=task_queue,
            )
            if curation_store is not None and maintenance_reads is not None
            else None
        ),
    )


def _maintenance_reads_for_reconciliation(
    capabilities: TaskRuntimeCapabilities,
) -> MaintenanceReadRepositoryLike | None:
    retrieval = getattr(capabilities.memory, "memory_retrieval", None)
    if callable(getattr(retrieval, "peek_memory", None)):
        return cast(MaintenanceReadRepositoryLike, retrieval)
    return cast(
        MaintenanceReadRepositoryLike | None,
        capabilities.mutation.relational_search,
    )


def build_default_task_handlers(
    provider: Any = None,
    agentic_provider: Any = None,
    *,
    provider_selection_inputs: ProviderSelectionInputs | None = None,
) -> dict[str, Callable[[Any, TaskRecord], Any]]:
    def scoped(ctx: ProviderSelectionContext, task_name: str, task: TaskRecord):
        inputs = provider_selection_inputs or _provider_selection_inputs_from_context(ctx)
        return _provider_for_task_inputs(inputs, provider, agentic_provider, task_name, task)

    return {
        SYSTEM1_INGEST_TASK_NAME: lambda ctx, task: handle_ingest_system1_task(ctx, task, scoped(ctx, SYSTEM1_INGEST_TASK_NAME, task)),
        SUMMARIZE_MEMORY_TASK_NAME: lambda ctx, task: handle_summarize_memory_task(ctx, task, scoped(ctx, SUMMARIZE_MEMORY_TASK_NAME, task)),
        EMBEDDING_REPAIR_TASK_NAME: handle_embedding_repair_task,
        DEDUPLICATOR_TASK_NAME: lambda ctx, task: handle_deduplicator_task(ctx, task, None),
        CURATOR_TASK_NAME: lambda ctx, task: handle_memory_curator_task(ctx, task, scoped(ctx, CURATOR_TASK_NAME, task)),
        PROJECT_MANAGER_TASK_NAME: handle_project_manager_task,
        FACT_CHECKER_TASK_NAME: handle_fact_checker_task,
        SWEEPER_TASK_NAME: handle_sweeper_task,
    }


def _provider_selection_inputs_from_context(
    ctx: ProviderCapabilities | ProviderSelectionContext,
) -> ProviderSelectionInputs:
    if isinstance(ctx, ProviderCapabilities):
        return ProviderSelectionInputs(
            config=ctx.config,
            ai_provider_registry=ctx.ai_provider_registry,
            provider_policy_events=ctx.provider_policy_events,
        )
    return ProviderSelectionInputs(
        config=ctx.config,
        ai_provider_registry=ctx.ai_provider_registry,
        provider_policy_events=ctx.provider_policy_events,
    )


def _provider_for_task_inputs(inputs: ProviderSelectionInputs, provider: Any, agentic_provider: Any, task_name: str, task: TaskRecord):
    selected = select_provider_for_inputs(
        inputs,
        provider,
        agentic_provider,
        task_name,
        task,
        agentic_task_names=AGENTIC_TASK_NAMES,
    )
    if selected is None:
        return None
    selected_provider_key = getattr(selected, "_provider_key", None)
    if selected_provider_key is not None:
        logger.debug("Selected provider for task", extra={"task_name": task_name, "provider_key": selected_provider_key})
    return selected


def _provider_for_task(ctx: ProviderSelectionContext, provider: Any, agentic_provider: Any, task_name: str, task: TaskRecord):
    return _provider_for_task_inputs(_provider_selection_inputs_from_context(ctx), provider, agentic_provider, task_name, task)


def bootstrap_background_tasks(
    ctx: BackgroundTaskCapabilities | BackgroundTaskBootstrapContext,
) -> None:
    capabilities = (
        ctx
        if isinstance(ctx, BackgroundTaskCapabilities)
        else BackgroundTaskCapabilities.from_context(ctx)
    )
    task_queue = cast(Any, capabilities.task_queue)
    if task_queue is None:
        return

    journal = cast(Any, capabilities.journal)

    drain_legacy_cleanup_tasks(task_queue)

    if journal is not None:
        schedule_system1_ingest(
            task_queue,
            journal,
            None,
            suppression_config=(
                None
                if capabilities.config is None
                else capabilities.config.ingest_suppression
            ),
        )

    for task_name, interval_seconds in AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS.items():
        ensure_recurring_task_scheduled(
            task_queue,
            journal=journal,
            task_name=task_name,
            workspace_id=None,
            interval_seconds=interval_seconds,
        )


