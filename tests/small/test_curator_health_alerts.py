from __future__ import annotations

from types import SimpleNamespace

import pytest

from mcp_memory.core.task_handlers import CURATOR_TASK_NAME
from mcp_memory.management.agent_run_reporting import (
    CURATOR_NARRATIVE_ONLY,
    CURATOR_OBSERVED_MUTATION,
    CURATOR_VALID_NO_OP,
    curator_narrative_only_streak,
)
from mcp_memory.management.models import AgentRunHistoryPayload
from mcp_memory.management.operator_health_reporting import build_operator_health_alerts

pytestmark = pytest.mark.small


def _run(classification: str | None, *, completed_at: float, task_name: str = CURATOR_TASK_NAME):
    return AgentRunHistoryPayload(
        task_name=task_name,
        status="completed",
        started_at=completed_at - 30.0,
        completed_at=completed_at,
        duration_seconds=30.0,
        run_classification=classification,
    )


def test_streak_counts_consecutive_toolless_curator_runs() -> None:
    """Surface a run of curator passes that produced text and called nothing."""
    runs = [
        _run(CURATOR_NARRATIVE_ONLY, completed_at=300.0),
        _run(CURATOR_NARRATIVE_ONLY, completed_at=200.0),
        _run(CURATOR_NARRATIVE_ONLY, completed_at=100.0),
    ]

    assert curator_narrative_only_streak(runs) == 3


def test_streak_stops_at_the_newest_productive_run() -> None:
    """Treat the outage as over once the curator mutates again."""
    runs = [
        _run(CURATOR_NARRATIVE_ONLY, completed_at=400.0),
        _run(CURATOR_OBSERVED_MUTATION, completed_at=300.0),
        _run(CURATOR_NARRATIVE_ONLY, completed_at=200.0),
        _run(CURATOR_NARRATIVE_ONLY, completed_at=100.0),
    ]

    assert curator_narrative_only_streak(runs) == 1


def test_streak_ignores_run_ordering_in_the_input() -> None:
    """Judge recency by completion time, not by the order rows arrive in."""
    runs = [
        _run(CURATOR_NARRATIVE_ONLY, completed_at=100.0),
        _run(CURATOR_OBSERVED_MUTATION, completed_at=400.0),
        _run(CURATOR_NARRATIVE_ONLY, completed_at=200.0),
    ]

    assert curator_narrative_only_streak(runs) == 0


def test_streak_ignores_other_agents_and_investigated_no_ops() -> None:
    """Count only curator runs, and only the ones that never reached a tool."""
    runs = [
        _run(None, completed_at=500.0, task_name="sweeper"),
        _run(CURATOR_NARRATIVE_ONLY, completed_at=400.0),
        _run(None, completed_at=350.0, task_name="ingest-system1"),
        _run(CURATOR_NARRATIVE_ONLY, completed_at=300.0),
        _run(CURATOR_VALID_NO_OP, completed_at=200.0),
        _run(CURATOR_NARRATIVE_ONLY, completed_at=100.0),
    ]

    assert curator_narrative_only_streak(runs) == 2


def test_streak_is_zero_without_curator_runs() -> None:
    """Stay quiet when the window holds no curator activity at all."""
    assert curator_narrative_only_streak([]) == 0
    assert curator_narrative_only_streak([_run(None, completed_at=100.0, task_name="sweeper")]) == 0


def _healthy_alert_inputs(recent_runs):
    return {
        "health": SimpleNamespace(
            runtime_active=True,
            search=SimpleNamespace(degraded=False),
            execution_attempts=SimpleNamespace(stale_attempt_count=0, dead_subprocess_count=0),
        ),
        "log_summary": SimpleNamespace(by_level={}),
        "recent_runs": recent_runs,
        "recent_failures": [],
        "recent_retries": [],
        "conversation_counts": {},
        "provider_policy": SimpleNamespace(stats=[SimpleNamespace(value=0) for _ in range(3)]),
    }


def test_health_alerts_report_a_toolless_curator_streak() -> None:
    """Stop reporting an all-clear while the curator repeatedly reaches no tools."""
    runs = [_run(CURATOR_NARRATIVE_ONLY, completed_at=float(step)) for step in (300, 200, 100)]

    alerts = build_operator_health_alerts(**_healthy_alert_inputs(runs))

    assert "curator_narrative_only_streak" in alerts


def test_health_alerts_stay_quiet_below_the_streak_threshold() -> None:
    """Tolerate an isolated toolless pass without crying wolf."""
    runs = [
        _run(CURATOR_NARRATIVE_ONLY, completed_at=300.0),
        _run(CURATOR_NARRATIVE_ONLY, completed_at=200.0),
        _run(CURATOR_OBSERVED_MUTATION, completed_at=100.0),
    ]

    alerts = build_operator_health_alerts(**_healthy_alert_inputs(runs))

    assert alerts == []

