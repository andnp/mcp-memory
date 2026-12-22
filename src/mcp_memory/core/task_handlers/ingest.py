from __future__ import annotations

import asyncio
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from random import Random
from typing import Any, cast

from searchkernel.ingestion import embed_in_batches
from searchkernel.utils.similarity import cosine_similarity_lists

from mcp_memory.context import ApplicationContext
from mcp_memory.core.ingest_apply import IngestWriteContext, apply_decisions
from mcp_memory.core.ingest_candidates import CandidateSearch, gather_candidates
from mcp_memory.core.ingest_claim_lifecycle import (
    _finalize_claimed_ingest_entries as _finalize_claimed_ingest_entries,
)
from mcp_memory.core.ingest_claim_lifecycle import (
    _journal_entry_payload,
    _record_ingest_tool_invocation,
)
from mcp_memory.core.ingest_claim_lifecycle import (
    _recorded_ingest_entry_dispositions as _recorded_ingest_entry_dispositions,
)
from mcp_memory.core.ingest_claim_lifecycle import (
    _recorded_ingest_handled_entry_ids as _recorded_ingest_handled_entry_ids,
)
from mcp_memory.core.ingest_claim_lifecycle import (
    _recorded_ingest_run_metadata as _recorded_ingest_run_metadata,
)
from mcp_memory.core.ingest_claim_lifecycle import (
    _recorded_ingest_tool_usage as _recorded_ingest_tool_usage,
)
from mcp_memory.core.ingest_claim_lifecycle import (
    _recorded_ingest_touched_memory_ids as _recorded_ingest_touched_memory_ids,
)
from mcp_memory.core.ingest_claim_lifecycle import (
    _reset_recorded_ingest_handled_entry_ids as _reset_recorded_ingest_handled_entry_ids,
)
from mcp_memory.core.ingest_decision import IngestDecisionSet, IngestThought
from mcp_memory.core.ingest_prompt import decide_ingest_batch, fit_batch_to_budget
from mcp_memory.core.ports.journal import JournalEntry
from mcp_memory.core.ports.tasks import TaskRecord
from mcp_memory.core.providers.interfaces import JSONTaskProvider
from mcp_memory.core.system1_scheduling import resolve_pending_workspace_id
from mcp_memory.core.task_handlers.constants import DEFAULT_INGEST_BATCH_SIZE
from mcp_memory.core.task_handlers.workspace_resolution import resolve_task_or_context_workspace_id

# ---------------------------------------------------------------------------
# ingest_support: result building and normalization helpers
# ---------------------------------------------------------------------------

def _build_ingest_result(
    *,
    created_ids: list[str],
    claimed_ids: list[int],
    deleted_ids: list[int],
    recoverable_ids: list[int],
    released_ids: list[int],
    meaningful_actions: int,
    semantic_entry_dispositions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    entry_dispositions = _finalize_entry_dispositions(
        claimed_ids=claimed_ids,
        recoverable_ids=recoverable_ids,
        released_ids=released_ids,
        semantic_entry_dispositions=semantic_entry_dispositions or [],
    )
    touched_memory_ids = _memory_ids_for_dispositions(entry_dispositions, {"appended", "created", "matched_existing"})
    return {
        "created_memory_ids": created_ids,
        "claimed_entry_ids": claimed_ids,
        "deleted_entry_ids": deleted_ids,
        "recoverable_entry_ids": recoverable_ids,
        "released_entry_ids": released_ids,
        "meaningful_actions": meaningful_actions,
        "processed_entry_ids": recoverable_ids,
        "entry_dispositions": entry_dispositions,
        "touched_memory_ids": touched_memory_ids,
        "appended_memory_ids": _memory_ids_for_dispositions(entry_dispositions, {"appended"}),
        "matched_memory_ids": _memory_ids_for_dispositions(entry_dispositions, {"appended", "matched_existing"}),
    }


def _finalize_entry_dispositions(
    *,
    claimed_ids: list[int],
    recoverable_ids: list[int],
    released_ids: list[int],
    semantic_entry_dispositions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    recoverable_entry_id_set = set(recoverable_ids)
    released_entry_id_set = set(released_ids)
    semantic_by_entry_id: dict[int, dict[str, Any]] = {}
    for disposition in semantic_entry_dispositions:
        entry_id = disposition.get("entry_id")
        if isinstance(entry_id, int) and not isinstance(entry_id, bool) and entry_id > 0:
            semantic_by_entry_id[entry_id] = disposition

    finalized: list[dict[str, Any]] = []
    for entry_id in claimed_ids:
        finalization_status = "recoverable" if entry_id in recoverable_entry_id_set else "released"
        semantic_disposition = semantic_by_entry_id.get(entry_id)
        if semantic_disposition is None:
            finalized.append(
                {
                    "entry_id": entry_id,
                    "disposition": "released_unhandled" if entry_id in released_entry_id_set else "recoverable_unclassified",
                    "finalization_status": finalization_status,
                }
            )
            continue

        finalized_disposition = {
            **semantic_disposition,
            "finalization_status": finalization_status,
        }
        finalized.append(finalized_disposition)
    return finalized


def _memory_ids_for_dispositions(entry_dispositions: list[dict[str, Any]], included_dispositions: set[str]) -> list[str]:
    return sorted(
        {
            memory_id.strip()
            for disposition in entry_dispositions
            if disposition.get("disposition") in included_dispositions
            for memory_id in [disposition.get("memory_id")]
            if isinstance(memory_id, str) and memory_id.strip()
        }
    )

# ---------------------------------------------------------------------------
# ingest_batch_support: batch grouping and processing
# ---------------------------------------------------------------------------

SEMANTIC_CLUSTER_SIZE = 5
SEMANTIC_SIMILARITY_THRESHOLD = 0.3
TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_:-]+")
FIFO_GROUPING_STRATEGY = "fifo"


async def process_ingest_batch(
    ctx: ApplicationContext,
    task: TaskRecord,
    provider: JSONTaskProvider,
    *,
    workspace_id: str,
    entries: Sequence[JournalEntry],
) -> dict[str, Any]:
    assert ctx.journal is not None
    assert ctx.repository is not None
    thoughts = [IngestThought(entry.id, entry.content, entry.workspace_id, entry.timestamp) for entry in entries]
    # A run that stopped before finalizing has already written some of these.
    written = ctx.repository.find_ingested_memory_ids(
        {thought.entry_id: thought.timestamp for thought in thoughts}
    )
    outcomes: list[dict[str, Any]] = [
        {
            "entry_id": entry_id,
            "disposition": "matched_existing",
            "memory_id": memory_id,
            "reason": "already written by an earlier run",
        }
        for entry_id, memory_id in written.items()
    ]
    unwritten = [thought for thought in thoughts if thought.entry_id not in written]
    if unwritten:
        gathered = await asyncio.to_thread(
            gather_candidates,
            cast(CandidateSearch, ctx.relational_search),
            ctx.repository,
            unwritten,
        )
        decision_set = await decide_ingest_batch(provider, fit_batch_to_budget(gathered))
        claimed = set(ctx.journal.get_claimed_entry_ids(task.id))
        still_claimed = IngestDecisionSet(
            tuple(item for item in decision_set.decisions if claimed.issuperset(item.entry_ids)),
            decision_set.rejections,
        )
        thoughts_by_id = {thought.entry_id: thought for thought in unwritten}
        write_context = IngestWriteContext(ctx.repository, task.id, thoughts_by_id, workspace_id)
        outcomes.extend(apply_decisions(write_context, still_claimed))

    handled_ids = [item["entry_id"] for item in outcomes if item["disposition"] != "released_unhandled"]
    claimed_ids, recoverable_ids, released_ids = _finalize_claimed_ingest_entries(
        ctx,
        task_id=task.id,
        handled_entry_ids=handled_ids,
    )
    writes = {
        (item["disposition"], item["memory_id"])
        for item in outcomes
        if item["disposition"] in {"created", "appended"}
    }
    return {
        "created_ids": sorted(memory_id for disposition, memory_id in writes if disposition == "created"),
        "claimed_ids": claimed_ids,
        "recoverable_ids": recoverable_ids,
        "released_ids": released_ids,
        "meaningful_actions": len(writes) or int(bool(recoverable_ids)),
        "mutations": len(writes),
        "entry_dispositions": outcomes,
    }


def build_ingest_groups(
    ctx: ApplicationContext,
    entries,
    workspace_id: str,
    *,
    task_id: str | None = None,
    grouping_strategy: str = FIFO_GROUPING_STRATEGY,
):
    return _build_ingest_groups(
        ctx,
        entries,
        workspace_id,
        task_id=task_id,
        grouping_strategy=grouping_strategy,
    )


def resolve_entry_workspace_ids(entries, fallback_workspace_id: str) -> list[str]:
    return _resolve_entry_workspace_ids(entries, fallback_workspace_id)


def format_entries(entries) -> str:
    return _format_entries(entries)


def _group_related_entries(entries, threshold: float = 0.3, *, seed_entries=None):
    if not entries:
        return []

    ordered_seed_entries = list(entries if seed_entries is None else seed_entries)
    word_sets = {entry.id: set(entry.content.lower().split()) for entry in entries}
    entry_by_id = {entry.id: entry for entry in entries}
    used: set[int] = set()
    groups = []

    for entry in ordered_seed_entries:
        if entry.id in used:
            continue
        group = [entry_by_id[entry.id]]
        used.add(entry.id)

        for candidate in entries:
            if candidate.id in used or candidate.id == entry.id:
                continue
            intersection = len(word_sets[entry.id] & word_sets[candidate.id])
            union = len(word_sets[entry.id] | word_sets[candidate.id])
            if union > 0 and intersection / union >= threshold:
                group.append(candidate)
                used.add(candidate.id)

        groups.append(group)

    return groups


def _build_ingest_groups(
    ctx: ApplicationContext,
    entries,
    workspace_id: str,
    *,
    task_id: str | None = None,
    grouping_strategy: str = FIFO_GROUPING_STRATEGY,
):
    embedder = getattr(ctx, "embedder", None)
    vector_store = getattr(ctx, "vector_store", None)
    seed_entries = _seed_entries_for_grouping(entries, task_id=task_id, grouping_strategy=grouping_strategy)
    if embedder is None or vector_store is None:
        return _group_related_entries(entries, seed_entries=seed_entries)

    entry_map = {entry.id: entry for entry in entries}
    embeddings = embed_in_batches(
        [entry.content for entry in entries],
        provider=embedder,
        batch_size=max(len(entries), 1),
    )
    by_id = {}
    for entry, embedding in zip(entries, embeddings, strict=True):
        by_id[entry.id] = embedding
        vector_store.upsert(
            source_kind="thought",
            source_id=str(entry.id),
            workspace_id=workspace_id,
            model_name=embedder.model_name,
            embedding=embedding,
        )

    pending_ids = [entry.id for entry in entries]
    remaining = set(pending_ids)
    groups = []
    for entry in seed_entries:
        if entry.id not in remaining:
            continue
        seed_embedding = by_id[entry.id]
        scored = [
            (
                candidate_id,
                _entry_similarity(
                    entry_map[entry.id].content,
                    entry_map[candidate_id].content,
                    cosine_similarity_lists(seed_embedding, by_id[candidate_id]),
                ),
            )
            for candidate_id in pending_ids
            if candidate_id in remaining
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        group_ids = [
            candidate_id
            for candidate_id, score in scored
            if candidate_id == entry.id or score >= SEMANTIC_SIMILARITY_THRESHOLD
        ][:SEMANTIC_CLUSTER_SIZE]
        for group_id in group_ids:
            remaining.discard(group_id)
        groups.append([entry_map[group_id] for group_id in group_ids])

    return groups or _group_related_entries(entries, seed_entries=seed_entries)


def _entry_similarity(left: str, right: str, semantic_similarity: float) -> float:
    left_tokens = {token.lower() for token in TOKEN_PATTERN.findall(left)}
    right_tokens = {token.lower() for token in TOKEN_PATTERN.findall(right)}
    lexical_similarity = 0.0
    if left_tokens and right_tokens:
        lexical_similarity = len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
    return max(semantic_similarity, lexical_similarity)


def _seed_entries_for_grouping(entries, *, task_id: str | None, grouping_strategy: str):
    if grouping_strategy == FIFO_GROUPING_STRATEGY or not entries:
        return list(entries)
    rng = Random(task_id or "ingest-grouping")
    seeded_entries = list(entries)
    rng.shuffle(seeded_entries)
    return seeded_entries


def _resolve_entry_workspace_ids(entries, fallback_workspace_id: str) -> list[str]:
    workspace_ids = sorted(
        {
            entry.workspace_id.strip()
            for entry in entries
            if isinstance(entry.workspace_id, str) and entry.workspace_id.strip()
        }
    )
    if workspace_ids:
        return workspace_ids
    return [fallback_workspace_id]


def _format_entries(entries) -> str:
    lines: list[str] = []
    for entry in entries:
        timestamp = datetime.fromtimestamp(entry.timestamp, tz=UTC)
        lines.append(f"- [{timestamp.strftime('%Y-%m-%d %H:%M')}] {entry.content}")
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# ingest_claim_batch_support: grouping strategy resolution and batch payload
# ---------------------------------------------------------------------------

SEMANTIC_SEEDED_GROUPING_STRATEGY = "semantic-seeded"
LEXICAL_SEEDED_GROUPING_STRATEGY = "lexical-seeded"
INGEST_GROUPING_STRATEGIES = (
    FIFO_GROUPING_STRATEGY,
    SEMANTIC_SEEDED_GROUPING_STRATEGY,
    LEXICAL_SEEDED_GROUPING_STRATEGY,
)


def _requested_grouping_strategy(values: dict[str, Any]) -> str | None:
    raw_value = values.get("grouping_strategy")
    if isinstance(raw_value, str) and raw_value.strip():
        return raw_value.strip()
    return None


def _resolve_grouping_strategy(
    ctx: ApplicationContext,
    *,
    requested_strategy: str | None,
) -> tuple[str, str | None]:
    embedder = getattr(ctx, "embedder", None)
    vector_store = getattr(ctx, "vector_store", None)
    default_strategy = (
        SEMANTIC_SEEDED_GROUPING_STRATEGY
        if embedder is not None and vector_store is not None
        else LEXICAL_SEEDED_GROUPING_STRATEGY
    )
    if requested_strategy is None:
        return default_strategy, None
    if requested_strategy not in INGEST_GROUPING_STRATEGIES:
        return default_strategy, "unknown_requested_grouping_strategy"
    if requested_strategy == SEMANTIC_SEEDED_GROUPING_STRATEGY and (embedder is None or vector_store is None):
        return LEXICAL_SEEDED_GROUPING_STRATEGY, "semantic_grouping_unavailable"
    return requested_strategy, None


def build_next_ingest_batch_payload(ctx: ApplicationContext, arguments: dict[str, Any]) -> dict[str, Any]:
    if ctx.journal is None:
        return {"status": "error", "error": "journal_not_initialized"}

    from mcp_memory.toolkit.arg_validation import optional_positive_int, optional_string, require_string

    task_id = require_string(arguments, "task_id")
    requested_workspace_id = optional_string(arguments, "workspace_id")
    journal_workspace_id = resolve_pending_workspace_id(
        ctx.journal,
        requested_workspace_id,
    )
    workspace_id = requested_workspace_id or ctx.workspace_id or "workspace-unknown"
    batch_size = optional_positive_int(arguments, "batch_size", DEFAULT_INGEST_BATCH_SIZE)
    grouping_strategy_requested = optional_string(arguments, "grouping_strategy")
    grouping_strategy_used, grouping_fallback_reason = _resolve_grouping_strategy(
        ctx,
        requested_strategy=grouping_strategy_requested,
    )

    entries = ctx.journal.claim_pending(
        task_id=task_id,
        limit=batch_size,
        workspace_id=journal_workspace_id,
    )
    groups = build_ingest_groups(
        ctx,
        entries,
        workspace_id,
        task_id=task_id,
        grouping_strategy=grouping_strategy_used,
    )
    pending_remaining = ctx.journal.count_by_status(workspace_id=journal_workspace_id).get("pending", 0)
    _record_ingest_tool_invocation(
        ctx,
        task_id=task_id,
        tool_name="internal_get_next_ingest_batch",
        mutation=False,
    )
    payload = {
        "status": "ok",
        "task_id": task_id,
        "requested_grouping_strategy": grouping_strategy_requested,
        "grouping_strategy_used": grouping_strategy_used,
        "grouping_fallback_reason": grouping_fallback_reason,
        "claimed_entry_ids": [entry.id for entry in entries],
        "pending_remaining": pending_remaining,
        "has_more": pending_remaining > 0,
        "group_count": len(groups),
        "groups": [
            {
                "group_index": index,
                "entries": [_journal_entry_payload(entry) for entry in group],
            }
            for index, group in enumerate(groups)
        ],
    }
    return payload

# ---------------------------------------------------------------------------
# ingest_run_support: run accumulator
# ---------------------------------------------------------------------------

@dataclass
class IngestRunAccumulator:
    created_ids: list[str] = field(default_factory=list)
    claimed_ids: list[int] = field(default_factory=list)
    recoverable_ids: list[int] = field(default_factory=list)
    released_ids: list[int] = field(default_factory=list)
    semantic_entry_dispositions: list[dict[str, Any]] = field(default_factory=list)
    meaningful_actions: int = 0
    mutations: int = 0
    batches_processed: int = 0

    def absorb_batch_result(self, batch_result: dict[str, Any]) -> None:
        self.batches_processed += 1
        self.created_ids.extend(batch_result["created_ids"])
        self.claimed_ids.extend(batch_result["claimed_ids"])
        self.recoverable_ids.extend(batch_result["recoverable_ids"])
        self.released_ids.extend(batch_result["released_ids"])
        self.semantic_entry_dispositions.extend(batch_result["entry_dispositions"])
        self.meaningful_actions += int(batch_result["meaningful_actions"])
        self.mutations += int(batch_result["mutations"])

    def build_handler_result(
        self,
        *,
        requested_grouping_strategy: str | None,
        grouping_strategy_used: str,
        grouping_fallback_reason: str | None,
        pending_remaining: int,
    ) -> dict[str, Any]:
        result = _build_ingest_result(
            created_ids=self.created_ids,
            claimed_ids=sorted(set(self.claimed_ids)),
            deleted_ids=[],
            recoverable_ids=sorted(set(self.recoverable_ids)),
            released_ids=sorted(set(self.released_ids)),
            meaningful_actions=self.meaningful_actions,
            semantic_entry_dispositions=self.semantic_entry_dispositions,
        )
        counts = Counter(item["disposition"] for item in result["entry_dispositions"])
        return result | {
            "summary": ", ".join(f"{count} {name}" for name, count in sorted(counts.items())),
            "mutations": self.mutations,
            "requested_grouping_strategy": requested_grouping_strategy,
            "grouping_strategy_used": grouping_strategy_used,
            "grouping_fallback_reason": grouping_fallback_reason,
            "batches_processed": self.batches_processed,
            "pending_remaining": pending_remaining,
        }


def should_continue_ingest_run(*, consumed_entries: int, pending_remaining: int) -> bool:
    if consumed_entries <= 0:
        return False
    return pending_remaining > 0

# ---------------------------------------------------------------------------
# ingest_preflight_support: preflight state
# ---------------------------------------------------------------------------

DEFAULT_INGEST_MAX_BATCHES_PER_RUN = 1


@dataclass(frozen=True)
class IngestPreflightState:
    journal_workspace_id: object
    workspace_id: str
    batch_size: int
    max_batches_per_run: int
    pending_count_before_run: int
    requested_grouping_strategy: str | None
    grouping_strategy_used: str
    grouping_fallback_reason: str | None
    provider: Any


def build_ingest_preflight_state(
    ctx: ApplicationContext,
    task: TaskRecord,
    provider: Any,
) -> IngestPreflightState:
    assert ctx.journal is not None
    journal = ctx.journal
    journal_workspace_id = resolve_pending_workspace_id(
        journal,
        task.data.get("journal_workspace_id", task.workspace_id),
    )
    batch_size = int(task.data.get("batch_size", DEFAULT_INGEST_BATCH_SIZE))
    max_batches_per_run = max(1, int(task.data.get("max_batches_per_run", DEFAULT_INGEST_MAX_BATCHES_PER_RUN)))
    pending_count_before_run = journal.count_by_status(workspace_id=journal_workspace_id).get("pending", 0)
    workspace_id = resolve_task_or_context_workspace_id(
        ctx,
        task,
        fallback="workspace-unknown",
    ) or "workspace-unknown"
    requested_grouping_strategy = _requested_grouping_strategy(task.data)
    grouping_strategy_used, grouping_fallback_reason = _resolve_grouping_strategy(
        ctx,
        requested_strategy=requested_grouping_strategy,
    )
    return IngestPreflightState(
        journal_workspace_id=journal_workspace_id,
        workspace_id=workspace_id,
        batch_size=batch_size,
        max_batches_per_run=max_batches_per_run,
        pending_count_before_run=pending_count_before_run,
        requested_grouping_strategy=requested_grouping_strategy,
        grouping_strategy_used=grouping_strategy_used,
        grouping_fallback_reason=grouping_fallback_reason,
        provider=provider,
    )


# ---------------------------------------------------------------------------
# Main handlers
# ---------------------------------------------------------------------------

def _idle_ingest_result(preflight: IngestPreflightState, *, reason: str) -> dict[str, Any]:
    return {
        **_build_ingest_result(
            created_ids=[],
            claimed_ids=[],
            deleted_ids=[],
            recoverable_ids=[],
            released_ids=[],
            meaningful_actions=0,
        ),
        "requested_grouping_strategy": preflight.requested_grouping_strategy,
        "grouping_strategy_used": preflight.grouping_strategy_used,
        "grouping_fallback_reason": preflight.grouping_fallback_reason,
        "reason": reason,
    }


async def handle_ingest_system1_task(
    ctx: ApplicationContext,
    task: TaskRecord,
    provider: Any = None,
) -> dict[str, Any]:
    if ctx.journal is None or ctx.repository is None or ctx.relational_search is None:
        return _build_ingest_result(
            created_ids=[],
            claimed_ids=[],
            deleted_ids=[],
            recoverable_ids=[],
            released_ids=[],
            meaningful_actions=0,
        )
    journal = ctx.journal
    preflight = build_ingest_preflight_state(ctx, task, provider)
    if preflight.pending_count_before_run <= 0:
        return _idle_ingest_result(preflight, reason="no_pending_entries")
    provider = preflight.provider
    if provider is None:
        return _idle_ingest_result(preflight, reason="no_provider")

    run_state = IngestRunAccumulator()

    try:
        while run_state.batches_processed < preflight.max_batches_per_run:
            entries = journal.claim_pending(
                task_id=task.id,
                limit=preflight.batch_size,
                workspace_id=preflight.journal_workspace_id,
            )
            if not entries:
                break

            batch_result = await process_ingest_batch(
                ctx,
                task,
                provider,
                workspace_id=preflight.workspace_id,
                entries=entries,
            )
            run_state.absorb_batch_result(batch_result)
            pending_remaining = journal.count_by_status(workspace_id=preflight.journal_workspace_id).get("pending", 0)
            if not should_continue_ingest_run(
                consumed_entries=len(batch_result["recoverable_ids"]),
                pending_remaining=pending_remaining,
            ):
                break

        return run_state.build_handler_result(
            requested_grouping_strategy=preflight.requested_grouping_strategy,
            grouping_strategy_used=preflight.grouping_strategy_used,
            grouping_fallback_reason=preflight.grouping_fallback_reason,
            pending_remaining=journal.count_by_status(workspace_id=preflight.journal_workspace_id).get("pending", 0),
        )
    except BaseException:
        journal.release_claims(task.id)
        raise
