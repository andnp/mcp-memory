from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Callable, cast
from uuid import UUID

from mcp_memory.context import ApplicationContext
from mcp_memory.core.curation_identity import (
    candidate_revision_token,
    graph_token,
    record_token,
)
from mcp_memory.core.ports.curation import CandidateDisposition, CurationCandidateState
from mcp_memory.core.sampling import (
    ANOMALY_STRATEGY,
    BOUNDED_NOISE_STRATEGY,
    COLD_STORAGE_STRATEGY,
    NEVER_SURFACED_STRATEGY,
    ORPHAN_LOW_SUPPORT_STRATEGY,
    QUALITY_SIGNAL_STRATEGY,
    SEMANTIC_STRATEGY,
    SamplingBatch,
)
from mcp_memory.core.task_handlers.constants import DEFAULT_AGENT_SCAN_LIMIT
from mcp_memory.core.task_handlers.maintenance_framework import (
    support_counts_for_candidates,
)
from mcp_memory.retrieval_telemetry_store import RetrievalTelemetryRepository


def _sampling_task_id(task: Any) -> str:
    return task.task_id if hasattr(task, "task_id") else task.id


CURATOR_MAX_SEED_RECORDS = 24
CURATOR_CANDIDATE_POOL_MULTIPLIER = 3
CURATOR_MAX_BATCH_RECORDS = 32
CURATOR_MAX_MEMORY_CHARS = 3000
CURATOR_STABILIZATION_WINDOW_SECONDS = 3600.0
CURATOR_NO_OP_COOLDOWN_BASE = timedelta(hours=6)
CURATOR_NO_OP_COOLDOWN_MAX = timedelta(days=7)
CURATOR_LOW_READ_REVIEW_THRESHOLD = 3
CURATOR_LOW_CONVERSION_EXPOSURE_THRESHOLD = 3
CURATOR_LOW_CONVERSION_MAX_RATE = 0.25
CURATOR_THIN_SPLIT_CHILD_MAX_CHARS = 800
CURATOR_COLD_RETIREMENT_SECONDS = 60 * 24 * 60 * 60
_CURATOR_DURABLE_DATE_MARKERS = (
    "deadline",
    "release",
    "incident",
    "historical decision",
    "decided",
    "postmortem",
    "decision",
    "constraint",
    "root cause",
    "effective",
    "as of",
)
_CURATOR_WORK_LOG_MARKERS = (
    "work log",
    "worklog",
    "standup",
    "daily log",
    "progress update",
    "today i",
    "worked on",
    "refactor notes",
    "change log",
    "daily update",
)
_CURATOR_STATUS_RESIDUE_MARKERS = (
    "completed",
    "finished",
    "in progress",
    "blocked on",
    "status update",
    "todo:",
    "next step",
)
_CURATOR_EXECUTION_DETAIL_MARKERS = (
    "ran ",
    "retry",
    "stack trace",
    "debugging",
    "debug output",
    "command output",
    "test output",
    "temporary",
    "workaround",
    "test suite",
    "when i started",
    "already red",
    "didn't fix",
    "did not fix",
)
_CURATOR_DURABLE_CONTENT_MARKERS = (
    "decision",
    "policy",
    "lesson",
    "root cause",
    "deadline",
    "release",
    "incident",
    "historical",
)
CURATOR_ALLOWED_STRATEGIES = (
    SEMANTIC_STRATEGY,
    ANOMALY_STRATEGY,
    COLD_STORAGE_STRATEGY,
    NEVER_SURFACED_STRATEGY,
    ORPHAN_LOW_SUPPORT_STRATEGY,
    BOUNDED_NOISE_STRATEGY,
    QUALITY_SIGNAL_STRATEGY,
)
_CURATOR_BACKEND_STRATEGIES = (
    "retrieval-quality",
    "oversized/thin",
    COLD_STORAGE_STRATEGY,
    NEVER_SURFACED_STRATEGY,
    "orphan/low-support",
    QUALITY_SIGNAL_STRATEGY,
    "seeded-random",
)



@dataclass(frozen=True)
class CuratorSizePolicy:
    target_max_chars: int
    acceptable_max_chars: int
    split_threshold_chars: int


CURATOR_SIZE_POLICY = CuratorSizePolicy(
    target_max_chars=1600,
    acceptable_max_chars=CURATOR_MAX_MEMORY_CHARS,
    split_threshold_chars=CURATOR_MAX_MEMORY_CHARS,
)


def is_cold_retirable(record: Any, cutoff: str) -> bool:
    return record.created_at < cutoff and all(
        timestamp is None or timestamp < cutoff for timestamp in (record.last_accessed_at, record.last_surfaced_at)
    )


def review_seed_records(ctx: ApplicationContext, payload: dict[str, Any]) -> list[Any]:
    if ctx.repository is None:
        return []
    ordered_ids = _ordered_packet_memory_ids(payload)
    if not ordered_ids:
        return []
    records: list[Any] = []
    for memory_id in ordered_ids:
        if not isinstance(memory_id, str):
            continue
        record = ctx.repository.get_memory(memory_id)
        if record is None or record.status != "active":
            continue
        records.append(record)
    return records


def review_sampling_batch(payload: dict[str, Any], seed_records: list[Any]) -> SamplingBatch:
    requested_strategy = payload.get("strategy_used")
    if not isinstance(requested_strategy, str):
        requested_strategy = None
    candidate_count = payload.get("candidate_count")
    if not isinstance(candidate_count, int):
        candidate_count = len(seed_records)
    strategy_selection_mode = payload.get("strategy_selection_mode")
    if not isinstance(strategy_selection_mode, str):
        strategy_selection_mode = None
    strategy_selection_reason = payload.get("strategy_selection_reason")
    if not isinstance(strategy_selection_reason, str):
        strategy_selection_reason = None
    strategy_selection_scores = payload.get("strategy_selection_scores")
    if not isinstance(strategy_selection_scores, dict):
        strategy_selection_scores = None
    return SamplingBatch(
        requested_strategy=requested_strategy,
        strategy_used=requested_strategy or "none",
        strategy_fallback_reason=None,
        candidate_count=candidate_count,
        records=seed_records,
        strategy_selection_mode=strategy_selection_mode,
        strategy_selection_reason=strategy_selection_reason,
        strategy_selection_scores=strategy_selection_scores,
    )


def is_oversized_curator_memory(record) -> bool:
    return len(record.content.strip()) > CURATOR_SIZE_POLICY.split_threshold_chars


def retrieval_friction_flags(record) -> list[str]:
    flags: list[str] = []
    normalized_summary = _normalize_curator_text(getattr(record, "summary", None))
    normalized_content = _normalize_curator_text(
        " ".join(
            str(value)
            for value in (
                getattr(record, "title", None),
                getattr(record, "summary", None),
                getattr(record, "content", None),
            )
            if value
        )
    )
    if normalized_summary.startswith(("covers ", "added ")):
        flags.append("generic_summary")
    if record.type == "observation" and not record.tags:
        flags.append("untagged_observation")
    if getattr(record, "last_surfaced_at", None) and record.read_count <= CURATOR_LOW_READ_REVIEW_THRESHOLD:
        flags.append("surfaced_low_read")
    metadata = getattr(record, "metadata", {})
    retrieval_stats = metadata.get("retrieval_engagement", {}) if isinstance(metadata, dict) else {}
    search_count = retrieval_stats.get("search_count") if isinstance(retrieval_stats, dict) else None
    converted_search_count = (
        retrieval_stats.get("converted_search_count") if isinstance(retrieval_stats, dict) else None
    )
    if isinstance(search_count, int) and search_count >= CURATOR_LOW_CONVERSION_EXPOSURE_THRESHOLD:
        conversion_rate = (
            0.0
            if not isinstance(converted_search_count, int)
            else converted_search_count / search_count
        )
        if conversion_rate <= CURATOR_LOW_CONVERSION_MAX_RATE:
            flags.append("low_read_conversion")
    metadata = getattr(record, "metadata", {})
    if isinstance(metadata, dict) and metadata.get("split_from_memory_id") and len(record.content.strip()) <= CURATOR_THIN_SPLIT_CHILD_MAX_CHARS:
        flags.append("thin_split_child")
    if is_oversized_curator_memory(record):
        flags.append("oversized_blob")
    has_durable_date_context = any(marker in normalized_content for marker in _CURATOR_DURABLE_DATE_MARKERS)
    has_date = bool(re.search(r"\b(?:20\d{2}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]20\d{2})\b", normalized_content))
    has_work_log_context = any(marker in normalized_content for marker in _CURATOR_WORK_LOG_MARKERS)
    if has_date and has_work_log_context and not has_durable_date_context:
        flags.append("dated_work_log")
    has_status_residue = any(marker in normalized_content for marker in _CURATOR_STATUS_RESIDUE_MARKERS)
    has_execution_detail = any(marker in normalized_content for marker in _CURATOR_EXECUTION_DETAIL_MARKERS)
    if has_status_residue:
        flags.append("task_completion_residue")
    if has_execution_detail:
        flags.append("transient_execution_detail")
    if has_status_residue and has_execution_detail and any(
        marker in normalized_content for marker in _CURATOR_DURABLE_CONTENT_MARKERS
    ):
        flags.append("mixed_durability_content")
    has_durable_content = any(marker in normalized_content for marker in _CURATOR_DURABLE_CONTENT_MARKERS)
    has_transient_context = has_work_log_context or has_date or any(
        marker in normalized_content
        for marker in ("did a refactor", "progress update", "change log", "daily update")
    )
    if (
        has_transient_context
        and (has_status_residue or has_execution_detail or has_work_log_context)
        and not has_durable_content
    ):
        flags.append("pure_transient_content")
    if (
        isinstance(metadata, dict)
        and metadata.get("created_via_ingest") is True
        and record.type in {"journal", "observation"}
        and (
            not record.tags
            or len(record.content.strip()) > 1600
            or normalized_summary.startswith(("covers ", "added "))
        )
    ):
        flags.append("raw_ingress")
    return flags


def build_support_counts(ctx: ApplicationContext, candidates: list) -> dict[str, int]:
    return support_counts_for_candidates(ctx, candidates)


def filter_curator_candidates(
    ctx: ApplicationContext,
    candidates: list[Any],
    *,
    now: datetime | None = None,
    suppress_destructive_actions: bool = True,
    preserve_memory_ids: set[str] | frozenset[str] = frozenset(),
) -> list[Any]:
    """Apply persisted no-op cooldown and edit stabilization to a candidate pool."""
    curation = getattr(ctx, "curation", None)
    get_state = getattr(curation, "get_candidate_state", None)
    put_state = getattr(curation, "put_candidate_state", None)
    compare_and_set_state = getattr(curation, "compare_and_set_candidate_state", None)
    if not callable(get_state):
        return candidates

    current_time = now or datetime.now(UTC)
    eligible: list[Any] = []
    for record in candidates:
        memory_id = _candidate_uuid(record.id)
        if memory_id is None:
            eligible.append(record)
            continue
        identity = curator_candidate_revision_token(ctx, record)
        state = cast(CurationCandidateState | None, get_state(memory_id))
        if state is not None and state.last_observed_revision_token != identity:
            update = {
                "last_observed_revision_token": identity,
                "cooldown_until": None,
                "consecutive_no_op_count": 0,
            }
            update.update(
                disposition=CandidateDisposition.PENDING,
                last_disposition_reason="candidate_revision_or_adjacency_changed",
            )
            updated = state.model_copy(update=update)
            if callable(compare_and_set_state):
                persisted = cast(
                    CurationCandidateState | None,
                    compare_and_set_state(memory_id, state.last_observed_revision_token, updated),
                )
                state = persisted
                if persisted is None:
                    state = cast(CurationCandidateState | None, get_state(memory_id))
            elif callable(put_state):
                put_state(updated)
                state = updated
        if record.id in preserve_memory_ids:
            eligible.append(record)
            continue
        if (
            state is not None
            and state.cooldown_until is not None
            and state.cooldown_until > current_time
        ):
            continue
        if suppress_destructive_actions and has_recent_stabilizing_edit(ctx, memory_id, current_time):
            continue
        eligible.append(record)
    return eligible


def record_curator_no_op_dispositions(
    ctx: ApplicationContext,
    candidates: list[Any],
    *,
    now: datetime | None = None,
) -> None:
    """Persist a bounded cooldown for candidates examined without a mutation."""
    curation = getattr(ctx, "curation", None)
    get_state = getattr(curation, "get_candidate_state", None)
    compare_and_set_state = getattr(curation, "compare_and_set_candidate_state", None)
    if not callable(get_state) or not callable(compare_and_set_state):
        return

    current_time = now or datetime.now(UTC)
    for record in candidates:
        memory_id = _candidate_uuid(record.id)
        if memory_id is None:
            continue
        identity = curator_candidate_revision_token(ctx, record)
        previous = cast(CurationCandidateState | None, get_state(memory_id))
        if previous is not None and previous.last_observed_revision_token != identity:
            continue
        no_op_count = 1 if previous is None else previous.consecutive_no_op_count + 1
        cooldown = min(
            CURATOR_NO_OP_COOLDOWN_MAX,
            CURATOR_NO_OP_COOLDOWN_BASE * 2 ** min(no_op_count - 1, 10),
        )
        updated = (
            CurationCandidateState(memory_id=memory_id)
            if previous is None
            else previous
        ).model_copy(
            update={
                "last_observed_revision_token": identity,
                "disposition": CandidateDisposition.COOLDOWN,
                "consecutive_no_op_count": no_op_count,
                "cooldown_until": current_time + cooldown,
                "last_disposition_reason": "agent_no_mutations",
            }
        )
        compare_and_set_state(
            memory_id,
            None if previous is None else previous.last_observed_revision_token,
            updated,
        )


def curator_candidate_revision_token(ctx: ApplicationContext, record: Any) -> str:
    """Return the stable semantic-plus-adjacency identity used by candidate state."""
    edges = candidate_edges(ctx, record.id)
    return candidate_revision_token(record_token(record), graph_token(record.id, edges))


def candidate_edges(ctx: ApplicationContext, memory_id: str) -> list[dict[str, Any]]:
    repository = getattr(ctx, "repository", None)
    get_links = getattr(repository, "get_links", None)
    if not callable(get_links):
        return []
    links = [
        *cast(list[Any], get_links(memory_id, direction="outgoing")),
        *cast(list[Any], get_links(memory_id, direction="incoming")),
    ]
    return [
        {
            "source_id": link.source_id,
            "target_id": link.target_id,
            "type": getattr(link, "link_type", getattr(link, "type", "")),
            "context": getattr(link, "context", None),
        }
        for link in links
    ]


def _candidate_uuid(memory_id: Any) -> UUID | None:
    try:
        return UUID(str(memory_id))
    except (TypeError, ValueError):
        return None


def has_recent_stabilizing_edit(ctx: ApplicationContext, memory_id: UUID, now: datetime) -> bool:
    history = getattr(ctx, "mutation_history", None)
    list_events = getattr(history, "list_events", None)
    if not callable(list_events):
        return False
    try:
        events = cast(list[Any], list_events(memory_id=memory_id, limit=50))
    except Exception:
        return False
    for event in events:
        created_at = getattr(event, "created_at", None)
        if created_at is None:
            continue
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=UTC)
        age = (now - created_at).total_seconds()
        family = getattr(event, "family", None)
        family_name = "" if family is None else str(family)
        if 0 <= age <= CURATOR_STABILIZATION_WINDOW_SECONDS and (
            str(getattr(event, "actor_kind", "")) == "user" or family_name not in {"", "curator"}
        ):
            return True
    return False


def collect_curator_backend_candidates(
    ctx: ApplicationContext,
    task: Any,
    *,
    frontier_limit: int,
    configured_limit: int | None = None,
    expand_for_exclusions: bool = False,
) -> list[Any]:
    """Build a bounded global candidate pool, without the cooldown and stabilization filter."""
    if ctx.repository is None:
        return []

    query_candidates = getattr(ctx.repository, "query_maintenance_candidates", None)
    if not callable(query_candidates):
        return []

    query_limit = _curator_backend_query_limit(
        task,
        frontier_limit,
        configured_limit=configured_limit,
        expand_for_exclusions=expand_for_exclusions,
    )
    candidates_by_id: dict[str, Any] = {}
    for strategy in _CURATOR_BACKEND_STRATEGIES:
        records = cast(
            list[Any],
            query_candidates(
                strategy,
                limit=query_limit,
                status="active",
                include_superseded=False,
                seed=_sampling_task_id(task),
            ),
        )
        for record in records:
            candidates_by_id[record.id] = record

    telemetry = getattr(ctx, "retrieval_telemetry", None)
    engagement_stats: Callable[[list[str]], dict[str, dict[str, int]]] | None = getattr(
        telemetry, "engagement_stats", None
    )
    if not callable(engagement_stats):
        telemetry = RetrievalTelemetryRepository(
            getattr(ctx, "db_manager", None),
            workspace_id=getattr(ctx, "workspace_id", None),
        )
        engagement_stats = telemetry.engagement_stats
    if engagement_stats is None:
        stats = {}
    else:
        stats = engagement_stats(list(candidates_by_id))
    for record in candidates_by_id.values():
        engagement = stats.get(record.id)
        if engagement:
            record.metadata["retrieval_engagement"] = {
                "search_count": engagement["search_count"],
                "converted_search_count": engagement["converted_search_count"],
            }

    return list(candidates_by_id.values())


def _curator_backend_query_limit(
    task: Any,
    frontier_limit: int,
    *,
    configured_limit: int | None = None,
    expand_for_exclusions: bool = False,
) -> int:
    if configured_limit is None:
        configured_limit = DEFAULT_AGENT_SCAN_LIMIT
    requested_limit = max(configured_limit, frontier_limit) if expand_for_exclusions else configured_limit
    return max(
        1,
        min(
            requested_limit,
            CURATOR_MAX_BATCH_RECORDS * CURATOR_CANDIDATE_POOL_MULTIPLIER,
        ),
    )


def _normalize_curator_text(value: str | None) -> str:
    return " ".join((value or "").strip().lower().split())


def _ordered_packet_memory_ids(payload: dict[str, Any]) -> list[str]:
    ordered_ids: list[str] = []
    for key in ("seed_memory_ids", "candidate_memory_ids", "support_memory_ids"):
        memory_ids = payload.get(key)
        if not isinstance(memory_ids, list):
            continue
        for memory_id in memory_ids:
            if not isinstance(memory_id, str) or memory_id in ordered_ids:
                continue
            ordered_ids.append(memory_id)
    return ordered_ids
