from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from uuid import UUID, uuid5

from mcp_memory.core.curation_models import CurationVerificationDescriptor, VerificationOperation
from mcp_memory.core.curation_verifier import MERGE_LINK_CONTEXT, SPLIT_LINK_CONTEXT, SPLIT_LINK_TYPE
from mcp_memory.core.curator_decision import (
    ArchiveDecision,
    CuratorDecision,
    MergeDecision,
    RewriteDecision,
    SplitDecision,
)
from mcp_memory.core.curator_group import CuratorGroup
from mcp_memory.curation_action_uow import (
    CurationActionStaleError,
    CurationActionStore,
    CurationTransaction,
    MutationResult,
)
from mcp_memory.mutation_history import has_active_protection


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
        elif isinstance(decision, MergeDecision):
            outcomes.append(_apply_merge(context, decision))
        elif isinstance(decision, SplitDecision):
            outcomes.append(_apply_split(context, decision))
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


def _apply_merge(context: CuratorWriteContext, decision: MergeDecision):
    memory_ids = (decision.canonical_id, *decision.source_ids)

    def apply(transaction: CurationTransaction):
        canonical = transaction.get_memory(decision.canonical_id)
        sources = [transaction.get_memory(source_id) for source_id in decision.source_ids]
        found = [source for source in sources if source is not None]
        if canonical is None or len(found) != len(sources):
            raise CurationActionStaleError("a merge target is missing")
        merged = [canonical, *found]
        previous = canonical.metadata.get("merged_source_ids")
        known_sources = previous if isinstance(previous, list) else []
        transaction.update_memory(
            decision.canonical_id,
            title=decision.text.title,
            summary=decision.text.summary,
            content=decision.text.content,
            tags=sorted({*decision.text.tags, *(tag for memory in merged for tag in memory.tags)}),
            workspace_ids=sorted({workspace for memory in merged for workspace in memory.workspace_ids}),
            metadata={
                **canonical.metadata,
                "merged_source_ids": sorted({*map(str, known_sources), *decision.source_ids}),
            },
        )
        for source_id in decision.source_ids:
            transaction.add_link(decision.canonical_id, source_id, "SUPERSEDES", MERGE_LINK_CONTEXT)
            transaction.update_memory(source_id, status="archived")
        descriptor = CurationVerificationDescriptor(
            operation="merge_memories",
            target_ids=[UUID(value) for value in memory_ids],
            canonical_id=UUID(decision.canonical_id),
            source_ids=[UUID(value) for value in decision.source_ids],
        )
        return MutationResult("merge_memories", list(memory_ids), descriptor)

    return _execute(context, "merge_memories", memory_ids, decision.reason, apply, guard_links=True)


def _apply_split(context: CuratorWriteContext, decision: SplitDecision):
    split_group_id = str(uuid5(context.run_id, f"split:{decision.memory_id}"))
    child_ids = [str(uuid5(UUID(split_group_id), str(index))) for index in range(1, len(decision.parts) + 1)]

    def apply(transaction: CurationTransaction):
        original = transaction.get_memory(decision.memory_id)
        if original is None:
            raise CurationActionStaleError("the split target is missing")
        for index, (child_id, part) in enumerate(zip(child_ids, decision.parts, strict=True), start=1):
            transaction.create_memory(
                memory_id=child_id,
                title=part.title,
                summary=part.summary,
                content=part.content,
                tags=list(part.tags),
                memory_type=original.type,
                workspace_ids=list(original.workspace_ids),
                metadata={
                    "split_from_memory_id": original.id,
                    "split_from_memory_title": original.title,
                    "split_group_id": split_group_id,
                    "split_part_index": index,
                    "split_part_count": len(child_ids),
                    "split_child_memory_ids": child_ids,
                    "split_sibling_memory_ids": [other for other in child_ids if other != child_id],
                },
            )
            transaction.add_link(child_id, original.id, SPLIT_LINK_TYPE, SPLIT_LINK_CONTEXT)
        transaction.update_memory(
            original.id,
            status="archived",
            metadata={
                **original.metadata,
                "split_group_id": split_group_id,
                "split_child_memory_ids": child_ids,
                "split_child_count": len(child_ids),
            },
        )
        descriptor = CurationVerificationDescriptor(
            operation="split_memory",
            target_ids=[UUID(original.id)],
            target_id=UUID(original.id),
            child_ids=[UUID(value) for value in child_ids],
            split_group_id=split_group_id,
            child_count=len(child_ids),
        )
        return MutationResult("split_memory", [original.id, *child_ids], descriptor)

    return _execute(context, "split_memory", (decision.memory_id,), decision.reason, apply, guard_links=True)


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
    def apply_unless_protected(transaction: CurationTransaction):
        # Read under the target locks, which adding a protection also takes.
        if any(has_active_protection(transaction.get_protections(memory_id)) for memory_id in memory_ids):
            raise CurationActionStaleError("a target memory is protected")
        return apply(transaction)

    try:
        context.action_store.execute_action(
            run_id=context.run_id,
            action_id=uuid5(context.run_id, f"{operation}:{':'.join(memory_ids)}"),
            target_ids=list(memory_ids),
            expected_tokens=expected_tokens,
            apply=apply_unless_protected,
            operation=operation,
            payload={"reason": reason, "packet_id": context.group.packet_id},
        )
    except CurationActionStaleError as error:
        return CuratorOutcome(operation, memory_ids, False, str(error))
    return CuratorOutcome(operation, memory_ids, True, reason)
