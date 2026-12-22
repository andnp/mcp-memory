from __future__ import annotations

import pytest

from mcp_memory.core.maintenance_schedule import CURATOR_TASK_NAME, SWEEPER_TASK_NAME
from mcp_memory.core.task_handlers import (
    AUTONOMOUS_RECURRING_MAINTENANCE_TASK_NAMES,
    AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS,
    RECURRING_TASK_INTERVAL_SECONDS,
    TASK_PRIORITIES,
    TRIGGERABLE_BACKGROUND_TASK_NAMES,
)
from mcp_memory.core.task_policy import DEFAULT_TASK_CLASS_BY_NAME

pytestmark = pytest.mark.small


RETIRED_MAINTENANCE_TASK_NAMES = (
    "project-manager",
    "fact-checker",
    "deduplicator",
    "conflict-screening",
    "dedup-prep",
    "tag-normalizer",
)


def test_retired_maintenance_names_are_absent_from_schedule_priority_and_policy() -> None:
    """Retired cleanup names must not be scheduled, prioritized, classed, or triggerable."""
    for removed_task_name in RETIRED_MAINTENANCE_TASK_NAMES:
        assert removed_task_name not in RECURRING_TASK_INTERVAL_SECONDS
        assert removed_task_name not in AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS
        assert removed_task_name not in AUTONOMOUS_RECURRING_MAINTENANCE_TASK_NAMES
        assert removed_task_name not in TASK_PRIORITIES
        assert removed_task_name not in DEFAULT_TASK_CLASS_BY_NAME
        assert removed_task_name not in TRIGGERABLE_BACKGROUND_TASK_NAMES


def test_autonomous_recurring_schedule_is_sweeper_and_curator() -> None:
    """Only the sweeper and memory-curator recur on their own, at their configured cadence."""
    assert AUTONOMOUS_RECURRING_MAINTENANCE_TASK_NAMES == (SWEEPER_TASK_NAME, CURATOR_TASK_NAME)
    assert AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS == {
        SWEEPER_TASK_NAME: 21600.0,
        CURATOR_TASK_NAME: 1800.0,
    }
