from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from uuid import UUID, uuid5

from mcp_memory.core.curation_models import CurationVerificationDescriptor, VerificationOperation
from mcp_memory.core.curator_decision import ArchiveDecision, CuratorDecision, RewriteDecision
from mcp_memory.core.curator_group import CuratorGroup
from mcp_memory.curation_action_uow import (
    CurationActionStaleError,
    CurationActionStore,
    CurationTransaction,
    MutationResult,
)


@dataclass(frozen=True, slots=True)
class CuratorWriteContext:
    action_store: CurationActionStore
    run_id: UUID
    group: CuratorGroup


@dataclass(frozen=True, slots=True)
class CuratorOutcome:
    operation: str
    memory_ids: tuple[str, ...]
    applied: bool
    reason: str


def apply_decisions(context: CuratorWriteContext, decisions: Sequence[CuratorDecision]):
    """Apply each change in its own transaction, so one stale target does not discard the rest."""
    outcomes: list[CuratorOutcome] = []
    for decision in decisions:
        if isinstance(decision, RewriteDecision):
            outcomes.append(_apply_rewrite(context, decision))
        elif isinstance(decision, ArchiveDecision):
            outcomes.append(_apply_archive(context, decision))
    return outcomes


def _apply_rewrite(context: CuratorWriteContext, decision: RewriteDecision):
    current = next(memory for memory in context.group.memories if memory.memory_id == decision.memory_id)
    unchanged = decision.text.content == current.content
    operation: VerificationOperation = "normalize_memory" if unchanged else "rewrite_memory"

    def apply(transaction: CurationTransaction):
        transaction.update_memory(
            decision.memory_id,
            title=decision.text.title,
            summary=decision.text.summary,
            content=decision.text.content,
            tags=list(decision.text.tags),
        )
        return MutationResult(operation, [decision.memory_id], _descriptor(operation, decision.memory_id))

    return _execute(context, operation, (decision.memory_id,), decision.reason, apply)


def _apply_archive(context: CuratorWriteContext, decision: ArchiveDecision):
    def apply(transaction: CurationTransaction):
        transaction.update_memory(decision.memory_id, status="archived")
        descriptor = CurationVerificationDescriptor(
            operation="archive_memory", target_ids=[UUID(decision.memory_id)], target_status="archived"
        )
        return MutationResult("archive_memory", [decision.memory_id], descriptor)

    return _execute(context, "archive_memory", (decision.memory_id,), decision.reason, apply, guard_links=True)


def _descriptor(operation: VerificationOperation, memory_id: str):
    return CurationVerificationDescriptor(operation=operation, target_ids=[UUID(memory_id)], target_status="active")


def _execute(
    context: CuratorWriteContext,
    operation: VerificationOperation,
    memory_ids: tuple[str, ...],
    reason: str,
    apply: Callable[[CurationTransaction], MutationResult],
    *,
    guard_links: bool = False,
):
    expected_tokens: dict[str, str] = {}
    for memory in context.group.memories:
        if memory.memory_id in memory_ids:
            expected_tokens[memory.memory_id] = memory.token
            if guard_links:
                expected_tokens[f"graph:{memory.memory_id}"] = memory.graph_token
    try:
        context.action_store.execute_action(
            run_id=context.run_id,
            action_id=uuid5(context.run_id, f"{operation}:{':'.join(memory_ids)}"),
            target_ids=list(memory_ids),
            expected_tokens=expected_tokens,
            apply=apply,
            operation=operation,
            payload={"reason": reason, "packet_id": context.group.packet_id},
        )
    except CurationActionStaleError as error:
        return CuratorOutcome(operation, memory_ids, False, str(error))
    return CuratorOutcome(operation, memory_ids, True, reason)
