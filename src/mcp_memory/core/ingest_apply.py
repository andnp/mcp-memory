from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from mcp_memory.core.ingest_candidates import CandidateReader
from mcp_memory.core.ingest_decision import (
    AppendDecision,
    CreateDecision,
    IgnoreDecision,
    IngestDecision,
    IngestDecisionSet,
    IngestThought,
    MatchDecision,
)
from mcp_memory.core.ingest_provenance import build_ingest_appended_metadata, build_ingest_created_metadata
from mcp_memory.core.ports.memory import MemoryMutationPort
from mcp_memory.core.task_handlers.agentic_guardrails import ingest_memory_quality_error


class IngestRepository(CandidateReader, MemoryMutationPort, Protocol): ...


@dataclass(frozen=True, slots=True)
class IngestWriteContext:
    repository: IngestRepository
    task_id: str
    thoughts_by_id: Mapping[int, IngestThought]
    fallback_workspace_id: str


@dataclass(frozen=True, slots=True)
class IngestOutcome:
    entry_ids: tuple[int, ...]
    disposition: str
    memory_id: str | None = None
    memory_title: str | None = None
    reason: str | None = None
    quote: str | None = None


def apply_decisions(context: IngestWriteContext, decision_set: IngestDecisionSet):
    outcomes = [
        *(_apply(context, decision) for decision in decision_set.decisions),
        *(IngestOutcome(item.entry_ids, "released_unhandled", reason=item.reason) for item in decision_set.rejections),
    ]
    return [
        {"entry_id": entry_id, "disposition": outcome.disposition}
        | {
            key: value
            for key, value in (
                ("memory_id", outcome.memory_id),
                ("memory_title", outcome.memory_title),
                ("reason", outcome.reason),
                ("quote", outcome.quote),
            )
            if value is not None
        }
        for outcome in outcomes
        for entry_id in outcome.entry_ids
    ]


def _apply(context: IngestWriteContext, decision: IngestDecision):
    match decision:
        case CreateDecision():
            return apply_create(context, decision)
        case AppendDecision():
            return apply_append(context, decision)
        case MatchDecision():
            return apply_match(context, decision)
        case IgnoreDecision():
            return IngestOutcome(decision.entry_ids, "ignored", reason=decision.reason)


def apply_match(context: IngestWriteContext, decision: MatchDecision):
    target = context.repository.get_memory(decision.memory_id)
    if target is None or target.status != "active":
        return IngestOutcome(decision.entry_ids, "released_unhandled", reason="matched memory is not active")
    return IngestOutcome(
        decision.entry_ids,
        "matched_existing",
        target.id,
        target.title,
        decision.reason,
        decision.quote,
    )


def apply_create(context: IngestWriteContext, decision: CreateDecision):
    quality_error = ingest_memory_quality_error(
        title=decision.title,
        content=decision.content,
        summary=decision.summary,
    )
    if quality_error is not None:
        return IngestOutcome(decision.entry_ids, "released_unhandled", reason=quality_error)
    record = context.repository.create_memory(
        title=decision.title,
        content=decision.content,
        summary=decision.summary,
        memory_type=decision.memory_type,
        tags=list(decision.tags),
        workspace_ids=_thought_workspace_ids(context, decision.entry_ids) or [context.fallback_workspace_id],
        metadata=build_ingest_created_metadata(task_id=context.task_id, entry_ids=list(decision.entry_ids)),
    )
    assert record is not None
    return IngestOutcome(decision.entry_ids, "created", record.id, record.title)


def apply_append(context: IngestWriteContext, decision: AppendDecision):
    target = context.repository.get_memory(decision.memory_id)
    if target is None or target.status != "active":
        return IngestOutcome(decision.entry_ids, "released_unhandled", reason="append target is not active")
    quality_error = ingest_memory_quality_error(
        title=target.title,
        content=decision.content,
        summary=decision.corrected_summary,
    )
    if quality_error is not None:
        return IngestOutcome(decision.entry_ids, "released_unhandled", reason=quality_error)
    content = target.content
    if decision.content not in content:
        content = f"{content.rstrip()}\n\n{decision.content}"
    updated = context.repository.update_memory(
        target.id,
        content=content,
        summary=decision.corrected_summary,
        workspace_ids=sorted({*target.workspace_ids, *_thought_workspace_ids(context, decision.entry_ids)}),
        metadata=build_ingest_appended_metadata(
            task_id=context.task_id,
            entry_ids=list(decision.entry_ids),
            metadata=target.metadata,
        ),
    )
    assert updated is not None
    return IngestOutcome(decision.entry_ids, "appended", updated.id, updated.title)


def _thought_workspace_ids(context: IngestWriteContext, entry_ids: tuple[int, ...]):
    workspace_ids = (context.thoughts_by_id[entry_id].workspace_id for entry_id in entry_ids)
    return sorted({workspace_id.strip() for workspace_id in workspace_ids if workspace_id and workspace_id.strip()})
