from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from mcp_memory.context import ApplicationContext
from mcp_memory.core.ingest_apply import IngestWriteContext, apply_decisions
from mcp_memory.core.ingest_candidates import CandidateSearch, gather_candidates
from mcp_memory.core.ingest_claim_lifecycle import (
    _finalize_claimed_ingest_entries as _finalize_claimed_ingest_entries,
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
# ingest_batch_support: deciding and applying one claimed batch
# ---------------------------------------------------------------------------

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

    def build_handler_result(self, *, pending_remaining: int) -> dict[str, Any]:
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
    return IngestPreflightState(
        journal_workspace_id=journal_workspace_id,
        workspace_id=workspace_id,
        batch_size=batch_size,
        max_batches_per_run=max_batches_per_run,
        pending_count_before_run=pending_count_before_run,
        provider=provider,
    )


# ---------------------------------------------------------------------------
# Main handlers
# ---------------------------------------------------------------------------

def _idle_ingest_result(*, reason: str) -> dict[str, Any]:
    return {
        **_build_ingest_result(
            created_ids=[],
            claimed_ids=[],
            deleted_ids=[],
            recoverable_ids=[],
            released_ids=[],
            meaningful_actions=0,
        ),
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
        return _idle_ingest_result(reason="no_pending_entries")
    provider = preflight.provider
    if provider is None:
        return _idle_ingest_result(reason="no_provider")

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
            pending_remaining=journal.count_by_status(workspace_id=preflight.journal_workspace_id).get("pending", 0),
        )
    except BaseException:
        journal.release_claims(task.id)
        raise
