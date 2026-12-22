from __future__ import annotations

import asyncio
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from random import Random
from typing import Any, Awaitable, Callable, cast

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
from mcp_memory.core.ports.search import INTERNAL_SEARCH_TOOL_NAME
from mcp_memory.core.ports.tasks import TaskRecord
from mcp_memory.core.providers.interfaces import JSONTaskProvider
from mcp_memory.core.system1_scheduling import resolve_pending_workspace_id
from mcp_memory.core.task_handlers.agentic_guardrails import build_ingest_guardrails
from mcp_memory.core.task_handlers.agentic_result_support import (
    build_tool_usage_summary,
    coerce_non_negative_int,
    coerce_text_summary,
    count_mutating_agentic_tool_calls,
    extract_agentic_tool_names,
    extract_embedded_json_object,
)
from mcp_memory.core.task_handlers.agentic_tool_tracking import (
    finalize_agentic_tool_tracking,
    prefer_deterministic_agentic_counts,
    reset_agentic_tool_tracking,
)
from mcp_memory.core.task_handlers.constants import DEFAULT_INGEST_BATCH_SIZE
from mcp_memory.core.task_handlers.workspace_resolution import resolve_task_or_context_workspace_id

# ---------------------------------------------------------------------------
# ingest_support: result building and normalization helpers
# ---------------------------------------------------------------------------

_INGEST_READ_ONLY_TOOL_NAMES = {
    "mcp_mcp-memory-internal_task_complete",
    "mcp_mcp-memory-internal_internal_get_next_ingest_batch",
    f"mcp_mcp-memory-internal_{INTERNAL_SEARCH_TOOL_NAME}",
    "mcp_mcp-memory-internal_internal_read_memory_record",
    "mcp_mcp-memory-internal_internal_list_memory_records",
    "mcp_mcp-memory-internal_internal_task_complete",
}


def _build_ingest_result(
    *,
    created_ids: list[str],
    claimed_ids: list[int],
    deleted_ids: list[int],
    recoverable_ids: list[int],
    released_ids: list[int],
    meaningful_actions: int,
    semantic_entry_dispositions: list[dict[str, Any]] | None = None,
    recorded_touched_memory_ids: list[str] | None = None,
) -> dict[str, Any]:
    entry_dispositions = _finalize_entry_dispositions(
        claimed_ids=claimed_ids,
        recoverable_ids=recoverable_ids,
        released_ids=released_ids,
        semantic_entry_dispositions=semantic_entry_dispositions or [],
    )
    touched_memory_ids = _merge_string_lists(
        _memory_ids_for_dispositions(entry_dispositions, {"appended", "created", "matched_existing"}),
        recorded_touched_memory_ids or [],
    )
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


def _normalize_ingest_agentic_result(agentic_result: Any) -> dict[str, Any]:
    parsed = agentic_result.parsed if isinstance(getattr(agentic_result, "parsed", None), dict) else {}
    response_payload = parsed
    response_text = parsed.get("response")
    if not _looks_like_ingest_agentic_final_json(response_payload) and isinstance(response_text, str):
        nested = _extract_embedded_json_object(response_text)
        if isinstance(nested, dict):
            response_payload = nested
    created_memory_ids = _coerce_string_list(response_payload.get("created_memory_ids"))
    entry_outcomes = _coerce_ingest_entry_outcomes(response_payload.get("entry_outcomes"))
    cluster_outcomes = _coerce_ingest_cluster_outcomes(response_payload.get("cluster_outcomes"))
    response_has_touched_memory_ids = "touched_memory_ids" in response_payload
    response_has_matched_memory_ids = "matched_memory_ids" in response_payload
    touched_memory_ids = _coerce_string_list(response_payload.get("touched_memory_ids"))
    matched_memory_ids = _coerce_string_list(response_payload.get("matched_memory_ids"))
    if not response_has_touched_memory_ids:
        touched_memory_ids = _merge_string_lists(
            created_memory_ids,
            _memory_ids_from_entry_outcomes(entry_outcomes),
        )
    if not response_has_matched_memory_ids:
        matched_memory_ids = _memory_ids_from_entry_outcomes(entry_outcomes, {"appended", "matched_existing"})
    return {
        "summary": _coerce_text_summary(getattr(agentic_result, "summary", None)) or _coerce_text_summary(response_payload.get("summary")),
        "created_memory_ids": created_memory_ids,
        "entry_outcomes": entry_outcomes,
        "cluster_outcomes": cluster_outcomes,
        "touched_memory_ids": touched_memory_ids,
        "matched_memory_ids": matched_memory_ids,
        "meaningful_actions": _coerce_non_negative_int(response_payload.get("meaningful_actions")),
    } | build_tool_usage_summary(parsed, read_only_tool_names=_INGEST_READ_ONLY_TOOL_NAMES)


def _build_semantic_entry_dispositions(
    entries,
    *,
    disposition: str,
    memory_id: str | None = None,
    memory_title: str | None = None,
    reason: str | None = None,
) -> list[dict[str, Any]]:
    return [
        _build_semantic_entry_disposition(
            entry_id=entry.id,
            disposition=disposition,
            memory_id=memory_id,
            memory_title=memory_title,
            reason=reason,
        )
        for entry in entries
    ]


def _build_semantic_entry_disposition(
    *,
    entry_id: int,
    disposition: str,
    memory_id: object = None,
    memory_title: object = None,
    reason: object = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "entry_id": entry_id,
        "disposition": disposition,
    }
    if isinstance(memory_id, str) and memory_id.strip():
        payload["memory_id"] = memory_id.strip()
    if isinstance(memory_title, str) and memory_title.strip():
        payload["memory_title"] = memory_title.strip()
    if isinstance(reason, str) and reason.strip():
        payload["reason"] = reason.strip()
    return payload


def _coerce_non_negative_int(value: object) -> int:
    return coerce_non_negative_int(value)


def _coerce_text_summary(value: object) -> str | None:
    return coerce_text_summary(value)


def _coerce_string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    normalized: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        stripped = item.strip()
        if stripped:
            normalized.append(stripped)
    return normalized


def _looks_like_ingest_agentic_final_json(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    ingest_contract_keys = {
        "summary",
        "created_memory_ids",
        "entry_outcomes",
        "touched_memory_ids",
        "matched_memory_ids",
        "meaningful_actions",
    }
    return any(key in value for key in ingest_contract_keys)


def _coerce_ingest_entry_outcomes(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []

    normalized: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        item_dict = cast(dict[str, Any], item)
        entry_id = item_dict.get("entry_id")
        if not isinstance(entry_id, int) or isinstance(entry_id, bool) or entry_id <= 0:
            continue
        raw_disposition = item_dict.get("disposition", item_dict.get("outcome"))
        if not isinstance(raw_disposition, str) or not raw_disposition.strip():
            continue
        normalized.append(
            _build_semantic_entry_disposition(
                entry_id=entry_id,
                disposition=raw_disposition.strip(),
                memory_id=item_dict.get("memory_id"),
                memory_title=item_dict.get("memory_title"),
                reason=item_dict.get("reason"),
            )
        )
    return normalized


def _coerce_ingest_cluster_outcomes(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []

    normalized: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        item_dict = cast(dict[str, Any], item)
        entry_ids = [
            entry_id
            for entry_id in item_dict.get("entry_ids", [])
            if isinstance(entry_id, int) and not isinstance(entry_id, bool) and entry_id > 0
        ]
        memory_ids = _coerce_string_list(item_dict.get("memory_ids"))
        disposition = item_dict.get("disposition")
        if not entry_ids or not isinstance(disposition, str) or not disposition.strip():
            continue
        payload: dict[str, Any] = {
            "entry_ids": sorted(set(entry_ids)),
            "disposition": disposition.strip(),
        }
        if memory_ids:
            payload["memory_ids"] = memory_ids
        reason = item_dict.get("reason")
        if isinstance(reason, str) and reason.strip():
            payload["reason"] = reason.strip()
        normalized.append(payload)
    return normalized


def _memory_ids_from_entry_outcomes(
    entry_outcomes: list[dict[str, Any]],
    included_dispositions: set[str] | None = None,
) -> list[str]:
    dispositions = included_dispositions or {"created", "appended", "matched_existing"}
    return _memory_ids_for_dispositions(entry_outcomes, dispositions)


# Non-writing verdicts need no tool evidence; write verdicts do, so they are excluded here.
# no_mutation is not terminal: it also means the model could not read its batch.
def _is_terminal_verdict(outcome: dict[str, Any]) -> bool:
    disposition = outcome.get("disposition")
    if disposition == "ignored":
        return True
    return disposition == "matched_existing" and bool(outcome.get("memory_id"))


def _terminal_verdict_dispositions(
    entry_outcomes: list[dict[str, Any]],
    *,
    claimed_entry_ids: set[int],
    handled_entry_ids: set[int],
) -> list[dict[str, Any]]:
    return [
        outcome
        for outcome in entry_outcomes
        if _is_terminal_verdict(outcome)
        and outcome.get("entry_id") in claimed_entry_ids
        and outcome.get("entry_id") not in handled_entry_ids
    ]


def _merge_string_lists(*values: list[str]) -> list[str]:
    return sorted({item for value in values for item in value})


def _extract_embedded_json_object(text: str) -> dict[str, Any] | None:
    return extract_embedded_json_object(text)


def _extract_agentic_tool_names(value: object) -> list[str]:
    return extract_agentic_tool_names(value)


def _count_mutating_agentic_tool_calls(value: object) -> int:
    return count_mutating_agentic_tool_calls(value, read_only_tool_names=_INGEST_READ_ONLY_TOOL_NAMES)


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
# ingest_agentic_support: agentic ingest pass
# ---------------------------------------------------------------------------

INGEST_APPEND_TOOL_NAME = "internal_ingest_append_memory"
INGEST_CREATE_TOOL_NAME = "internal_ingest_create_memory"


async def run_agentic_ingest_pass(
    ctx: ApplicationContext,
    task: TaskRecord,
    run_agent: Callable[[str], Awaitable[Any]],
    *,
    workspace_id: str,
    journal_workspace_id,
    batch_size: int,
    grouping_strategy: str,
    max_batches_per_run: int,
    pending_count_before_run: int,
) -> dict[str, Any] | None:
    _reset_recorded_ingest_handled_entry_ids(ctx, task.id)
    reset_agentic_tool_tracking(ctx, task.id, execution_epoch=task.execution_epoch)
    try:
        agentic_result = await run_agent(
            build_ingest_agent_prompt(
                task,
                workspace_id=workspace_id,
                batch_size=batch_size,
                grouping_strategy=grouping_strategy,
                max_batches_per_run=max_batches_per_run,
            )
        )
    except BaseException:
        finalize_agentic_tool_tracking(ctx, task.id)
        raise
    provider_reported = _normalize_ingest_agentic_result(agentic_result)
    normalized = prefer_deterministic_agentic_counts(
        provider_reported,
        deterministic_counts=finalize_agentic_tool_tracking(ctx, task.id),
    )
    recorded_run_metadata = _recorded_ingest_run_metadata(ctx, task.id)
    authoritative_tool_usage = {
        "tool_calls_executed": normalized["tool_calls_executed"],
        "mutations": normalized["mutations"],
        "tool_names_used": normalized["tool_names_used"],
    }
    meaningful_actions = max(normalized["meaningful_actions"], authoritative_tool_usage["mutations"])
    if (
        pending_count_before_run > 0
        and authoritative_tool_usage["tool_calls_executed"] <= 0
        and meaningful_actions <= 0
        and not normalized["created_memory_ids"]
    ):
        if ctx.journal is not None:
            ctx.journal.release_claims(task.id)
        return None

    semantic_entry_dispositions = recorded_run_metadata["entry_dispositions"]
    handled_entry_ids = recorded_run_metadata["handled_entry_ids"]
    touched_memory_ids = recorded_run_metadata["touched_memory_ids"]
    meaningful_actions = max(meaningful_actions, 1 if handled_entry_ids else 0)

    claimed_entry_ids = set(ctx.journal.get_claimed_entry_ids(task.id)) if ctx.journal is not None else set()
    verdict_dispositions = _terminal_verdict_dispositions(
        provider_reported["entry_outcomes"],
        claimed_entry_ids=claimed_entry_ids,
        handled_entry_ids=set(handled_entry_ids),
    )
    semantic_entry_dispositions = [*semantic_entry_dispositions, *verdict_dispositions]
    claimed_ids, recoverable_ids, released_ids = _finalize_claimed_ingest_entries(
        ctx,
        task_id=task.id,
        handled_entry_ids=[*handled_entry_ids, *(disposition["entry_id"] for disposition in verdict_dispositions)],
    )
    return {
        **_build_ingest_result(
            created_ids=normalized["created_memory_ids"],
            claimed_ids=claimed_ids,
            deleted_ids=[],
            recoverable_ids=recoverable_ids,
            released_ids=released_ids,
            meaningful_actions=meaningful_actions,
            semantic_entry_dispositions=semantic_entry_dispositions,
            recorded_touched_memory_ids=touched_memory_ids,
        ),
        "summary": normalized["summary"],
        "execution_mode": "agentic_mcp",
        "tool_calls_executed": authoritative_tool_usage["tool_calls_executed"],
        "mutations": authoritative_tool_usage["mutations"],
        "tool_names_used": authoritative_tool_usage["tool_names_used"],
        "provider_reported_tool_calls": provider_reported["tool_calls_executed"],
        "provider_reported_mutations": provider_reported["mutations"],
        "provider_reported_tool_names_used": provider_reported["tool_names_used"],
        "provider_reported_entry_outcomes": provider_reported["entry_outcomes"],
        "provider_reported_cluster_outcomes": provider_reported["cluster_outcomes"],
        "provider_reported_touched_memory_ids": provider_reported["touched_memory_ids"],
        "provider_reported_matched_memory_ids": provider_reported["matched_memory_ids"],
        "pending_remaining": 0
        if ctx.journal is None
        else ctx.journal.count_by_status(workspace_id=journal_workspace_id).get("pending", 0),
    }


def build_ingest_agent_prompt(
    task: TaskRecord,
    *,
    workspace_id: str,
    batch_size: int,
    grouping_strategy: str,
    max_batches_per_run: int,
) -> str:
    workspace_fallback_line = (
        f"Use workspace_id '{workspace_id}' when you need a fallback workspace for created or updated memories.\n"
        if workspace_id.strip() != "workspace-unknown"
        else ""
    )
    return (
        "You are the ingest-system1 maintenance agent for the global memory store.\n"
        "Use the workspace-local internal MCP maintenance tools directly.\n"
        "You are not a simple promotion script; your job is to integrate claimed System 1 thoughts while leaving the surrounding System 2 neighborhood tidier when safe and clearly beneficial.\n"
        f"Start with internal_get_next_ingest_batch using task_id='{task.id}', batch_size={batch_size}, and grouping_strategy='{grouping_strategy}'.\n"
        f"Aim to drain the queue for this task in one run by repeating internal_get_next_ingest_batch after each handled batch until has_more is false, no meaningful mutation is possible, or you have already processed {max_batches_per_run} batches in this run.\n"
        f"{build_ingest_guardrails()}\n"
        "A good memory is focused and durable: capture one finding, decision, anomaly, or reusable lesson with enough concrete evidence/context that another agent can trust it later.\n"
        "Good memory anatomy: a specific title, a summary that states the real conclusion instead of a generic 'Covers ...' / 'Added ...' phrase, concrete identifiers preserved in content, and a small set of useful tags when you create a new record.\n"
        "Bad memory patterns: routine progress logs, mixed unrelated topics, vague summaries, and tiny split-like fragments that are not useful on their own.\n"
        "Anti-bucket rule: do not append into a memory whose current title/scope is materially narrower than the new evidence. If the new evidence would broaden the topic into a catch-all bucket, prefer a new focused sibling memory or refactor the target first.\n"
        "Append only when the source entry and target memory clearly share the same subsystem, decision thread, or durable operational invariant. Generic overlap like 'infra', 'global scope', 'cleanup', or 'runtime' is not enough.\n"
        "Before appending, sanity-check that you can honestly complete the sentence 'This belongs in the target memory because both are fundamentally about ___." " If that blank would be vague or hand-wavy, do not append there.\n"
        "Standing ingest jobs: append into the right canonical memory, create a new narrow memory when novelty warrants it, lightly rewrite or resummarize touched memories when the batch reveals a clearer durable shape, split bloated targets that would become mixed-topic blobs, merge or archive stale leftovers when consolidation makes them obsolete, and clean up links when structure is obviously misleading or incomplete.\n"
        "Treat one claimed batch as a small maintenance campaign, not a one-thought-to-one-memory conveyor belt. Multiple claimed thoughts may belong in one focused memory, and one thought may justify refactoring an existing cluster before the best durable landing spot is clear.\n"
        "Only process journal entries claimed for this task.\n"
        f"Use {INTERNAL_SEARCH_TOOL_NAME}, internal_read_memory_record, and internal_list_memory_records to find append targets before mutating memories.\n"
        f"Tool mapping: prefer {INGEST_APPEND_TOOL_NAME} and {INGEST_CREATE_TOOL_NAME} whenever a mutation should consume claimed entry_ids directly. Use internal_update_memory_record for title/summary/content cleanup on touched memories, internal_split_memory_record for decompositions, internal_merge_memory_into_canonical for canonicalization, internal_archive_memory_record for safe cleanup, and internal_create_memory_link or internal_delete_memory_link when structural edge cleanup clearly improves retrieval. Include task_id='{task.id}' on those adjacent cleanup mutations so the run's telemetry stays attributable to the current ingest task.\n"
        "Search before creating: for each thought, search for an existing memory first. When a match exists, append with "
        f"{INGEST_APPEND_TOOL_NAME} (task_id='{task.id}', the claimed entry_ids, relevant workspace_ids, the content to append, and a concise summary when you already understand the updated memory). "
        f"Create with {INGEST_CREATE_TOOL_NAME} only when no existing memory fits (task_id='{task.id}', the claimed entry_ids, a focused title/content payload, 3-6 concrete tags when obvious, relevant workspace_ids, and a concise summary when cheap).\n"
        "When the best existing target is close but too narrow, prefer light refactoring first: rewrite/split/link the target or create a sibling memory before appending more detail.\n"
        "Prefer a narrowly named sibling memory over stuffing more detail into a broad operational bucket. Link related siblings when that helps retrieval.\n"
        "Use the generic append/create tools only when a non-ingest workflow truly requires them. After create/append, do any adjacent tidy-up work that is now clearly justified rather than leaving an obvious cleanup for a later run.\n"
        f"{workspace_fallback_line}"
        "Do not delete or release journal claims yourself; the handler finalizes claimed entries after your run based on actual memory mutations.\n"
        "Do not end after the first successful mutation if more claimed work remains and additional safe tidy maintenance is still obvious.\n"
        "Skip entries with no durable takeaway: task completion, queue progress, tool usage, repo state snapshots, runtime-health snapshots, and one-off validation summaries create nothing and are marked ignored.\n"
        "Preserve concrete symbols, file paths, thresholds, IDs, error strings, config keys, and commit refs when they appear in the source entries or supporting memories.\n"
        "When uncertain, prefer narrow concrete observations over broad abstraction.\n"
        "When multiple claimed entries only make sense together, keep them together: it is valid for one cluster of entries to justify a coordinated create+rewrite+link cleanup sequence, or for one entry to stay unchanged because its meaning depends on a sibling entry that you handled elsewhere in the same batch.\n"
        f"When your full ingest pass is complete, call task_complete with task_id='{task.id}', task_name='ingest-system1', and a short operational summary before your final JSON response.\n"
        "When finished, output final JSON only. Include explicit per-entry outcomes for every claimed entry you handled or intentionally left unchanged.\n"
        'Use an additive contract like {"summary": "...", "created_memory_ids": ["..."], "touched_memory_ids": ["..."], "matched_memory_ids": ["..."], "meaningful_actions": N, "entry_outcomes": [{"entry_id": 123, "disposition": "created"|"appended"|"matched_existing"|"ignored"|"no_mutation", "memory_id": "...", "reason": "..."}]}.\n'
        'When multi-thought dependencies matter, also include "cluster_outcomes": [{"entry_ids": [123, 124], "disposition": "created_cluster"|"appended_cluster"|"refactored_cluster"|"linked_cluster"|"ignored_cluster", "memory_ids": ["..."], "reason": "..."}] to explain the grouped reasoning.\n'
        "Do not make vague claims like 'matched existing canonical memories' unless the final JSON includes structured entry_outcomes with entry_id and memory_id for each such match.\n"
        "Provide a reason whenever an entry outcome is ignored, no_mutation, or matched_existing.\n"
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

    run_agent = getattr(provider, "run_agent", None)
    supports_agentic = getattr(provider, "supports_agentic", None)
    if callable(run_agent) and (not callable(supports_agentic) or supports_agentic()):
        try:
            agentic_pass_result = await run_agentic_ingest_pass(
                ctx,
                task,
                cast(Any, run_agent),
                workspace_id=preflight.workspace_id,
                journal_workspace_id=preflight.journal_workspace_id,
                batch_size=preflight.batch_size,
                grouping_strategy=preflight.grouping_strategy_used,
                max_batches_per_run=preflight.max_batches_per_run,
                pending_count_before_run=preflight.pending_count_before_run,
            )
            if agentic_pass_result is not None:
                return {
                    **agentic_pass_result,
                    "requested_grouping_strategy": preflight.requested_grouping_strategy,
                    "grouping_strategy_used": preflight.grouping_strategy_used,
                    "grouping_fallback_reason": preflight.grouping_fallback_reason,
                }
        except BaseException:
            journal.release_claims(task.id)
            raise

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


_build_ingest_agent_prompt = build_ingest_agent_prompt


def _cleanup_deleted_thought_embeddings(ctx: ApplicationContext, deleted_ids: list[int]) -> None:
    vector_store = getattr(ctx, "vector_store", None)
    embedder = getattr(ctx, "embedder", None)
    if vector_store is None:
        return
    model_name = None if embedder is None else embedder.model_name
    for entry_id in deleted_ids:
        vector_store.delete(
            source_kind="thought",
            source_id=str(entry_id),
            model_name=model_name,
        )
