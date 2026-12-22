from __future__ import annotations

import pytest

from mcp_memory.core.ports.journal import RepeatedClaimSummary
from mcp_memory.management.pipeline_alerts import (
    PIPELINE_ALERT_GRACE_SECONDS,
    RecurringTaskState,
    claim_loop_alert,
    recurring_task_alert,
)

pytestmark = pytest.mark.small


def test_claim_loop_alert_is_absent_without_repeated_thoughts() -> None:
    """No alert appears when no pending thought exceeds the claim limit."""
    assert claim_loop_alert(RepeatedClaimSummary(count=0, highest_claim_count=0)) is None


def test_claim_loop_alert_reports_thought_count_and_highest_claim_count() -> None:
    """The alert names how many thoughts are looping and the highest claim count among them."""
    alert = claim_loop_alert(RepeatedClaimSummary(count=2, highest_claim_count=5))

    assert alert is not None
    assert alert.key == "thought_claim_loop"
    assert alert.message == "2 pending thought(s) claimed more than 3 times; highest claim count is 5"


def _recurring_state(
    *,
    has_open_task: bool = False,
    idle_paused: bool = False,
    last_terminal_completed_at: float | None = 1000.0,
) -> RecurringTaskState:
    return RecurringTaskState(
        task_name="memory-curator",
        has_open_task=has_open_task,
        idle_paused=idle_paused,
        last_terminal_completed_at=last_terminal_completed_at,
    )


def test_recurring_alert_waits_for_the_grace_period_after_the_last_terminal_run() -> None:
    """A task is not reported missing until the grace period after its last terminal run has passed."""
    within_grace = recurring_task_alert(_recurring_state(), now=1000.0 + PIPELINE_ALERT_GRACE_SECONDS)
    past_grace = recurring_task_alert(_recurring_state(), now=1000.0 + PIPELINE_ALERT_GRACE_SECONDS + 1)

    assert within_grace is None
    assert past_grace is not None
    assert past_grace.key == "recurring_task_missing:memory-curator"
    assert past_grace.message == "memory-curator has no pending or running run since 1970-01-01 00:16 UTC"


def test_recurring_alert_is_absent_when_a_run_is_open_or_idle_paused() -> None:
    """An open successor or a deliberate idle pause means nothing is missing."""
    late = 1000.0 + PIPELINE_ALERT_GRACE_SECONDS + 1

    assert recurring_task_alert(_recurring_state(has_open_task=True), now=late) is None
    assert recurring_task_alert(_recurring_state(idle_paused=True), now=late) is None


def test_recurring_alert_is_absent_for_a_task_that_has_never_run() -> None:
    """A task with no terminal run has no date to measure from, so it is not reported."""
    assert recurring_task_alert(_recurring_state(last_terminal_completed_at=None), now=10**9) is None
