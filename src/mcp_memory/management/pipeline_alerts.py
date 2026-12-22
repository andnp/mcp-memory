from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from mcp_memory.core.maintenance_idle import should_preserve_idle_pause
from mcp_memory.core.ports.journal import RepeatedClaimSummary, System1JournalPort
from mcp_memory.core.ports.tasks import TaskQueue
from mcp_memory.core.task_handlers.constants import (
    AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS,
    SYSTEM1_INGEST_TASK_NAME,
)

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


def collect_pipeline_alerts(
    *,
    journal: System1JournalPort | None,
    task_queue: TaskQueue | None,
    now: float,
) -> list[PipelineAlert]:
    if journal is None or task_queue is None:
        return []
    alerts: list[PipelineAlert] = []
    claim_alert = claim_loop_alert(journal.summarize_repeated_claims(min_claim_count=CLAIM_LOOP_CLAIM_LIMIT))
    if claim_alert is not None:
        alerts.append(claim_alert)

    for summary in task_queue.summarize_task_runs(list(AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS), workspace_id=None):
        recurring_alert = recurring_task_alert(
            RecurringTaskState(
                task_name=summary.task_name,
                has_open_task=task_queue.find_open_task(summary.task_name, None) is not None,
                idle_paused=should_preserve_idle_pause(summary, journal, now=now),
                last_terminal_completed_at=summary.last_terminal_completed_at,
            ),
            now=now,
        )
        if recurring_alert is not None:
            alerts.append(recurring_alert)

    ingest_summary = task_queue.summarize_task_runs([SYSTEM1_INGEST_TASK_NAME], workspace_id=None)[0]
    ingest_alert = ingest_backlog_alert(
        IngestState(
            has_open_task=task_queue.find_open_task_any_workspace(SYSTEM1_INGEST_TASK_NAME) is not None,
            pending_count=journal.count_by_status().get("pending", 0),
            oldest_pending_at=journal.get_oldest_pending_timestamp(),
            last_terminal_completed_at=ingest_summary.last_terminal_completed_at,
        ),
        now=now,
    )
    if ingest_alert is not None:
        alerts.append(ingest_alert)
    return alerts
