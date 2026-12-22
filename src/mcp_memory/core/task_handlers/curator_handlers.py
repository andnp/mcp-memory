from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID, uuid4

from mcp_memory.context import ApplicationContext, TaskRuntimeContext
from mcp_memory.core.curation_models import CurationRunOutcome, campaign_hypothesis_from_payload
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
    compatibility_group_families,
)
from mcp_memory.core.sampling import SamplingBatch
from mcp_memory.core.task_handlers import curator_support
from mcp_memory.core.task_handlers.campaigns import campaign_metadata
from mcp_memory.core.task_handlers.curator_gather import gather_curator_group, select_curator_anchor
from mcp_memory.core.task_handlers.curator_seed_resolution import (
    CuratorSeedResolutionState,
    resolve_curator_seed_packet,
)
from mcp_memory.core.task_handlers.maintenance_framework import sampling_payload
from mcp_memory.core.task_handlers.maintenance_work_items import (
    complete_work_item,
    defer_work_item,
    release_work_item,
    work_item_result_metadata,
)
from mcp_memory.curation_records import CurationRun, CurationRunState


@dataclass(frozen=True)
class _CuratorSelection:
    batch: SamplingBatch
    anchors: list[MemoryRecord]
    group: CuratorGroup | None
    work_item: Any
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
    if isinstance(selection, dict):
        return selection
    run = _new_run(task, selection)
    try:
        await asyncio.to_thread(ctx.curation.create_run, run)
        if selection.group is None:
            await asyncio.to_thread(_close_run, ctx, run, CurationRunOutcome.NO_CANDIDATES)
            return _result(selection, run, CurationRunOutcome.NO_CANDIDATES, provider_calls=0)
        decisions = await decide_curator_group(provider, selection.group)
    except BaseException as error:
        await asyncio.to_thread(_abandon, ctx, run, selection, _failure_outcome(error))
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
    """Claim queued review work or sample an anchor, then gather its group.

    Returns a finished task result instead when queued work cannot be read yet.
    """
    work_item = _claim_review_work(ctx, task)
    try:
        hypothesis = campaign_hypothesis_from_payload(
            task.data
            if task.data.get("campaign_hypothesis") is not None or work_item is None
            else work_item.payload
        )
        batch = None
        resolution_metadata: dict[str, Any] = {}
        if work_item is not None:
            resolution = resolve_curator_seed_packet(ctx, work_item.payload)
            resolution_metadata = {} if resolution is None else resolution.metadata()
            state = None if resolution is None else resolution.state
            if resolution is not None and state == CuratorSeedResolutionState.TEMPORARILY_UNAVAILABLE:
                defer_work_item(
                    ctx,
                    work_item.id,
                    error=resolution.reason or "seed_resolution_temporarily_unavailable",
                    retry_delay_seconds=60.0,
                )
                return {
                    **resolution_metadata,
                    "summary": None,
                    "tool_calls_executed": 0,
                    "mutations": 0,
                    "claimed_work_item_count": 0,
                    "reason": "seed_resolution_temporarily_unavailable",
                }
            records: list[MemoryRecord] = []
            if state != CuratorSeedResolutionState.MALFORMED:
                records = list(
                    resolution.records
                    if resolution is not None
                    else curator_support.review_seed_records(ctx, work_item.payload)
                )
            records = [record for record in records if record.status == "active" and record.type != "journal"]
            if records:
                batch = curator_support.review_sampling_batch(work_item.payload, records)
            else:
                release_work_item(ctx, work_item.id)
                work_item = None
        if batch is None:
            batch = select_curator_anchor(ctx, task)
        anchors = list(batch.records)
        group = gather_curator_group(ctx, task, anchors)
        if group is not None:
            group = fit_group_to_budget(group)
        family_key = WORK_FAMILY_MEMORY_CURATION_REVIEW if work_item is None else work_item.family_key
        metadata = work_item_result_metadata(
            family_key=family_key,
            execution_lane=EXECUTION_LANE_AGENTIC,
            seed_source="direct_sampling" if work_item is None else "claimed_review_work_item",
            seed_records=[] if group is None else list(group.memories),
            claimed_work_item=work_item,
            campaign_hypothesis=hypothesis,
        )
        metadata.update(resolution_metadata)
        metadata.update(
            campaign_metadata(
                compatibility_group=COMPATIBILITY_GROUP_STRUCTURAL_REVIEW,
                origin_family=family_key,
                execution_lane=EXECUTION_LANE_AGENTIC,
            )
        )
        return _CuratorSelection(batch, anchors, group, work_item, metadata)
    except BaseException:
        if work_item is not None:
            release_work_item(ctx, work_item.id)
        raise


def _claim_review_work(ctx: ApplicationContext, task: TaskRecord):
    if ctx.work_items is None:
        return None
    claimed = ctx.work_items.claim_compatible_batch(
        family_keys=compatibility_group_families(COMPATIBILITY_GROUP_STRUCTURAL_REVIEW),
        execution_lane=EXECUTION_LANE_AGENTIC,
        lease_owner=task.id,
        limit=1,
        workspace_id=task.workspace_id,
    )
    return claimed[0] if claimed else None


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
        _abandon(ctx, run, selection, partial)
        raise
    if selection.work_item is not None:
        complete_work_item(ctx, selection.work_item.id)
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


def _abandon(ctx: ApplicationContext, run: CurationRun, selection: _CuratorSelection, outcome: CurationRunOutcome):
    _close_run(ctx, run, outcome)
    if selection.work_item is not None:
        release_work_item(ctx, selection.work_item.id)


def _cool_unchanged(ctx: ApplicationContext, group: CuratorGroup, outcomes: list[CuratorOutcome]):
    """Rest every reviewed memory that stayed as it was, so it is not asked about again at once."""
    assert ctx.repository is not None
    changed = {memory_id for outcome in outcomes if outcome.applied for memory_id in outcome.memory_ids}
    records = [ctx.repository.get_memory(memory.memory_id) for memory in group.memories]
    curator_support.record_curator_no_op_dispositions(
        ctx, [record for record in records if record is not None and record.id not in changed]
    )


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
        claimed_work_item_count=0 if selection.work_item is None else 1,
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
