from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from mcp_memory.core.ports.journal import RepeatedClaimSummary

CLAIM_LOOP_CLAIM_LIMIT = 3
PIPELINE_ALERT_GRACE_SECONDS = 15 * 60


@dataclass(frozen=True)
class PipelineAlert:
    key: str
    message: str


def claim_loop_alert(summary: RepeatedClaimSummary) -> PipelineAlert | None:
    if summary.count == 0:
        return None
    return PipelineAlert(
        key="thought_claim_loop",
        message=(
            f"{summary.count} pending thought(s) claimed more than {CLAIM_LOOP_CLAIM_LIMIT} times; "
            f"highest claim count is {summary.highest_claim_count}"
        ),
    )


@dataclass(frozen=True)
class RecurringTaskState:
    task_name: str
    has_open_task: bool
    idle_paused: bool
    last_terminal_completed_at: float | None


def recurring_task_alert(state: RecurringTaskState, *, now: float) -> PipelineAlert | None:
    if state.has_open_task or state.idle_paused or state.last_terminal_completed_at is None:
        return None
    missing_since = state.last_terminal_completed_at
    if now - missing_since <= PIPELINE_ALERT_GRACE_SECONDS:
        return None
    since = datetime.fromtimestamp(missing_since, UTC).strftime("%Y-%m-%d %H:%M UTC")
    return PipelineAlert(
        key=f"recurring_task_missing:{state.task_name}",
        message=f"{state.task_name} has no pending or running run since {since}",
    )


@dataclass(frozen=True)
class IngestState:
    has_open_task: bool
    pending_count: int
    oldest_pending_at: float | None
    last_terminal_completed_at: float | None


def ingest_backlog_alert(state: IngestState, *, now: float) -> PipelineAlert | None:
    if state.has_open_task or state.oldest_pending_at is None:
        return None
    missing_since = state.oldest_pending_at
    if state.last_terminal_completed_at is not None:
        missing_since = max(missing_since, state.last_terminal_completed_at)
    if now - missing_since <= PIPELINE_ALERT_GRACE_SECONDS:
        return None
    since = datetime.fromtimestamp(missing_since, UTC).strftime("%Y-%m-%d %H:%M UTC")
    return PipelineAlert(
        key="ingest_backlog_unscheduled",
        message=f"{state.pending_count} pending thought(s) have no open ingest task since {since}",
    )
