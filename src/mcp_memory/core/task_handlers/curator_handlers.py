from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID, uuid4

from mcp_memory.context import ApplicationContext, TaskRuntimeContext
from mcp_memory.core.curation_models import CurationRunOutcome
from mcp_memory.core.curation_reconciliation import CurationReconciler
from mcp_memory.core.curator_apply import CuratorOutcome, CuratorWriteContext, apply_decisions
from mcp_memory.core.curator_decision import CuratorDecisionSet
from mcp_memory.core.curator_group import CuratorGroup
from mcp_memory.core.curator_prompt import decide_curator_group, fit_group_to_budget
from mcp_memory.core.ports.memory import MemoryRecord
from mcp_memory.core.ports.tasks import TaskRecord
from mcp_memory.core.ports.work_items import (
    COMPATIBILITY_GROUP_STRUCTURAL_REVIEW,
    EXECUTION_LANE_AGENTIC,
    WORK_FAMILY_MEMORY_CURATION_REVIEW,
)
from mcp_memory.core.sampling import SamplingBatch
from mcp_memory.core.task_handlers import curator_support
from mcp_memory.core.task_handlers.campaigns import campaign_metadata
from mcp_memory.core.task_handlers.curator_gather import gather_curator_group, select_curator_anchor
from mcp_memory.core.task_handlers.maintenance_framework import sampling_payload
from mcp_memory.curation_records import CurationRun, CurationRunState


@dataclass(frozen=True)
class _CuratorSelection:
    batch: SamplingBatch
    anchors: list[MemoryRecord]
    group: CuratorGroup | None
    metadata: dict[str, Any]


async def handle_memory_curator_task(
    ctx: ApplicationContext | TaskRuntimeContext,
    task: TaskRecord,
    provider: Any = None,
) -> dict[str, Any]:
    """Offer one related group to the provider and apply the typed actions it returns."""
    ctx = cast(ApplicationContext, ctx)
    if ctx.repository is None:
        return {"summary": None, "tool_calls_executed": 0, "mutations": 0}
    if provider is None:
        return {
            "summary": None,
            "tool_calls_executed": 0,
            "mutations": 0,
            "reason": "provider_not_configured",
            "failure_details": {
                "reason_code": "provider_route_unavailable",
                "reason_category": "routing",
                "provider_key": None,
                "provider_profile": None,
                "model": None,
                "retry_count": 0,
                "another_route_available": False,
            },
        }
    if ctx.curation is None or ctx.curation_action_store is None:
        return {"summary": None, "tool_calls_executed": 0, "mutations": 0, "reason": "curation_run_unavailable"}

    selection = await asyncio.to_thread(_select, ctx, task)
    run = _new_run(task, selection)
    try:
        await asyncio.to_thread(ctx.curation.create_run, run)
        if selection.group is None:
            await asyncio.to_thread(_close_run, ctx, run, CurationRunOutcome.NO_CANDIDATES)
            return _result(selection, run, CurationRunOutcome.NO_CANDIDATES, provider_calls=0)
        decisions = await decide_curator_group(provider, selection.group)
    except BaseException as error:
        await asyncio.to_thread(_close_run, ctx, run, _failure_outcome(error))
        raise
    # One thread applies and closes the run, so a cancellation cannot leave it between the two.
    return await asyncio.to_thread(_apply, ctx, run, selection, decisions)


def _failure_outcome(error: BaseException):
    if isinstance(error, asyncio.CancelledError):
        return CurationRunOutcome.CANCELLED
    if isinstance(error, ValueError):
        return CurationRunOutcome.INVALID_PLAN
    return CurationRunOutcome.PROVIDER_FAILED


def _select(ctx: ApplicationContext, task: TaskRecord):
    """Sample an anchor and gather its group."""
    batch = select_curator_anchor(ctx, task)
    anchors = list(batch.records)
    group = gather_curator_group(ctx, task, anchors)
    if group is not None:
        group = fit_group_to_budget(group)
    metadata = {
        "work_item_family": WORK_FAMILY_MEMORY_CURATION_REVIEW,
        "seed_source": "direct_sampling",
        "seed_record_count": 0 if group is None else len(group.memories),
        **campaign_metadata(
            compatibility_group=COMPATIBILITY_GROUP_STRUCTURAL_REVIEW,
            origin_family=WORK_FAMILY_MEMORY_CURATION_REVIEW,
            execution_lane=EXECUTION_LANE_AGENTIC,
        ),
    }
    return _CuratorSelection(batch, anchors, group, metadata)


def _new_run(task: TaskRecord, selection: _CuratorSelection):
    try:
        task_id = UUID(task.id)
    except ValueError:
        task_id = None
    fallback = f"curator:{task.id}:{task.execution_epoch}"
    return CurationRun(
        run_id=uuid4(),
        task_id=task_id,
        execution_epoch=task.execution_epoch,
        frontier_key=f"curator:{task.id}",
        context_fingerprint=fallback if selection.group is None else selection.group.packet_id,
        selector_strategy=selection.batch.strategy_used,
        state=CurationRunState.EXECUTING,
    )


def _apply(ctx: ApplicationContext, run: CurationRun, selection: _CuratorSelection, decisions: CuratorDecisionSet):
    assert selection.group is not None and ctx.curation is not None and ctx.curation_action_store is not None
    write_context = CuratorWriteContext(ctx.curation_action_store, run.run_id, selection.group)
    try:
        outcomes = apply_decisions(write_context, decisions.decisions)
        outcome = _close_run(ctx, run, _run_outcome(outcomes, decisions))
        _cool_unchanged(ctx, selection.group, outcomes)
    except BaseException:
        applied = bool(ctx.curation.list_receipts(run.run_id))
        partial = CurationRunOutcome.PARTIALLY_APPLIED if applied else CurationRunOutcome.DEFERRED
        _close_run(ctx, run, partial)
        raise
    return _result(selection, run, outcome, provider_calls=1, decisions=decisions, outcomes=outcomes)


def _run_outcome(outcomes: list[CuratorOutcome], decisions: CuratorDecisionSet):
    applied = [outcome for outcome in outcomes if outcome.applied]
    if applied:
        skipped = len(applied) < len(outcomes) or bool(decisions.rejections)
        return CurationRunOutcome.PARTIALLY_APPLIED if skipped else CurationRunOutcome.APPLIED
    if outcomes:
        return CurationRunOutcome.STALE_PLAN
    return CurationRunOutcome.QUALITY_REJECTED if decisions.rejections else CurationRunOutcome.NO_OP


def _close_run(ctx: ApplicationContext, run: CurationRun, outcome: CurationRunOutcome):
    """Verify what was written and terminalize, returning the outcome the store holds."""
    assert ctx.curation is not None and ctx.repository is not None
    CurationReconciler(ctx.curation, ctx.repository).reconcile_run(run, applied_outcome=outcome)
    if not ctx.curation.list_receipts(run.run_id):
        ctx.curation.terminalize_run(run.run_id, run.state, outcome)
    stored = ctx.curation.get_run(run.run_id)
    return outcome if stored is None or stored.outcome is None else stored.outcome


def _cool_unchanged(ctx: ApplicationContext, group: CuratorGroup, outcomes: list[CuratorOutcome]):
    """Rest every reviewed memory that stayed as it was, so it is not asked about again at once."""
    assert ctx.repository is not None
    changed = {memory_id for outcome in outcomes if outcome.applied for memory_id in outcome.memory_ids}
    records = [ctx.repository.get_memory(memory.memory_id) for memory in group.memories]
    unchanged = [
        record
        for record in records
        if record is not None and record.id not in changed and not curator_support.is_protected(ctx, record.id)
    ]
    curator_support.record_curator_no_op_dispositions(ctx, unchanged)


def _result(
    selection: _CuratorSelection,
    run: CurationRun,
    outcome: CurationRunOutcome,
    *,
    provider_calls: int,
    decisions: CuratorDecisionSet | None = None,
    outcomes: list[CuratorOutcome] | None = None,
):
    applied = [item for item in outcomes or [] if item.applied]
    rejected = [
        {"memory_ids": list(item.memory_ids), "reason": item.reason}
        for item in (*(() if decisions is None else decisions.rejections), *(outcomes or []))
        if not (isinstance(item, CuratorOutcome) and item.applied)
    ]
    group = selection.group
    return sampling_payload(
        selection.batch,
        sampled_records=selection.anchors,
        extra=selection.metadata,
        seed_memory_ids=[] if group is None else [memory.memory_id for memory in group.memories],
        summary=None,
        execution_mode="curation_json",
        claimed_work_item_count=0,
        tool_calls_executed=0,
        mutations=len(applied),
        provider_calls_used=provider_calls,
        reason="no_seed_records" if outcome is CurationRunOutcome.NO_CANDIDATES else None,
        curation_outcome=outcome.value,
        curation_no_op_reason=None if applied else _no_op_reason(outcome),
        curation_run_id=str(run.run_id),
        packet_id=None if group is None else group.packet_id,
        rejections=rejected,
        curation_campaign_result={
            "outcome": outcome.value,
            "mutation_count": len(applied),
            "mutation_categories": dict(Counter(item.operation for item in applied)),
            "no_op_count": int(outcome is CurationRunOutcome.NO_OP),
            "verification_failure_count": int(outcome is CurationRunOutcome.VERIFICATION_FAILED),
            "budget_usage": {"provider_calls": provider_calls},
        },
    )


def _no_op_reason(outcome: CurationRunOutcome):
    return {
        CurationRunOutcome.NO_CANDIDATES: "no_candidates",
        CurationRunOutcome.NO_OP: "all_kept",
        CurationRunOutcome.QUALITY_REJECTED: "all_rejected",
        CurationRunOutcome.STALE_PLAN: "stale_targets",
    }.get(outcome)
