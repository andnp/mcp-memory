from __future__ import annotations

from datetime import datetime

import pytest

from mcp_memory.config import IngestSuppressionConfig, IngestSuppressionWindow
from mcp_memory.core.system1_scheduling import schedule_system1_ingest, schedule_system1_ingest_continuation
from mcp_memory.core.task_handlers import (
    SYSTEM1_AUTO_INGEST_RATE_LIMIT_SECONDS,
    SYSTEM1_INGEST_PRIORITY,
    SYSTEM1_INGEST_TASK_NAME,
)
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_journal import PostgresSystem1Journal
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue

pytestmark = pytest.mark.medium


def test_schedule_system1_ingest_debounces_then_pulls_forward_at_threshold(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)

    now = 100.0
    monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda: now)
    journal.record("note 0", workspace_id="workspace-a")

    scheduled = schedule_system1_ingest(queue, journal, "workspace-a", now=now)

    assert scheduled is not None
    assert scheduled.created is True
    assert scheduled.trigger == "system1_debounce"
    assert scheduled.task.available_at == 3700.0
    assert scheduled.task.priority == SYSTEM1_INGEST_PRIORITY

    for index in range(1, 40):
        now += 1.0
        monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda current=now: current)
        journal.record(f"note {index}", workspace_id="workspace-a")

    accelerated = schedule_system1_ingest(queue, journal, "workspace-a", now=now)

    assert accelerated is not None
    assert accelerated.created is False
    assert accelerated.trigger == "system1_threshold"
    assert accelerated.task.id == scheduled.task.id
    assert accelerated.task.available_at == now
    assert accelerated.task.priority == SYSTEM1_INGEST_PRIORITY


def test_schedule_system1_ingest_resets_debounce_on_new_activity_below_threshold(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)

    now = 100.0
    monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda: now)
    journal.record("note 0", workspace_id="workspace-a")

    initial = schedule_system1_ingest(queue, journal, "workspace-a", now=now)

    assert initial is not None
    assert initial.trigger == "system1_debounce"
    assert initial.task.available_at == 3700.0

    now = 160.0
    monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda: now)
    journal.record("note 1", workspace_id="workspace-a")

    rescheduled = schedule_system1_ingest(queue, journal, "workspace-a", now=now)

    assert rescheduled is not None
    assert rescheduled.created is False
    assert rescheduled.task.id == initial.task.id
    assert rescheduled.trigger == "system1_debounce"
    assert rescheduled.task.available_at == 3760.0


def test_schedule_system1_ingest_uses_one_global_auto_task_across_workspaces(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)

    first_now = 100.0
    monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda: first_now)
    journal.record("note a", workspace_id="workspace-a")

    first = schedule_system1_ingest(queue, journal, "workspace-a", now=first_now)

    assert first is not None
    assert first.created is True
    assert first.task.workspace_id is None
    assert first.task.data["workspace_id"] == "workspace-a"
    assert first.task.data["journal_workspace_id"] == "*"

    second_now = 160.0
    monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda: second_now)
    journal.record("note b", workspace_id="workspace-b")

    second = schedule_system1_ingest(queue, journal, "workspace-b", now=second_now)

    assert second is not None
    assert second.created is False
    assert second.task.id == first.task.id
    assert second.task.workspace_id is None
    assert second.task.data["workspace_id"] == "workspace-b"
    assert second.task.data["journal_workspace_id"] == "*"
    assert second.task.available_at == 3760.0


def test_schedule_system1_ingest_threshold_respects_rate_limit_boundary(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)

    recent_task = queue.enqueue(
        SYSTEM1_INGEST_TASK_NAME,
        workspace_id=None,
        data={"workspace_id": None},
        available_at=0.0,
        task_id="recent-completed-ingest",
    )
    assert queue.claim_next(now=90.0) is not None
    queue.complete(recent_task.id, completed_at=100.0)

    now = 1000.0
    monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda: now)
    journal.record("note 0", workspace_id="workspace-a")

    initial = schedule_system1_ingest(queue, journal, "workspace-a", now=now)

    assert initial is not None
    assert initial.trigger == "system1_debounce"
    assert initial.task.available_at == 4600.0

    for index in range(1, 40):
        now += 1.0
        monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda current=now: current)
        journal.record(f"note {index}", workspace_id="workspace-a")

    accelerated = schedule_system1_ingest(queue, journal, "workspace-a", now=now)

    assert accelerated is not None
    assert accelerated.created is False
    assert accelerated.task.id == initial.task.id
    assert accelerated.trigger == "system1_threshold_rate_limited"
    assert accelerated.task.available_at == 100.0 + SYSTEM1_AUTO_INGEST_RATE_LIMIT_SECONDS


def test_schedule_system1_ingest_does_not_delay_pending_manual_task(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)

    recent_task = queue.enqueue(
        SYSTEM1_INGEST_TASK_NAME,
        workspace_id=None,
        data={"workspace_id": None},
        available_at=0.0,
        task_id="recent-manual-success",
    )
    assert queue.claim_next(now=90.0) is not None
    queue.complete(recent_task.id, completed_at=100.0)

    manual_task = queue.enqueue(
        SYSTEM1_INGEST_TASK_NAME,
        workspace_id="workspace-a",
        data={"workspace_id": "workspace-a"},
        available_at=150.0,
        task_id="manual-pending-ingest",
    )

    now = 200.0
    monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda: now)
    journal.record("note 0", workspace_id="workspace-a")

    scheduled = schedule_system1_ingest(queue, journal, "workspace-a", now=now)

    assert scheduled is not None
    assert scheduled.created is False
    assert scheduled.task.id == manual_task.id
    assert scheduled.task.available_at == 150.0
    assert scheduled.task.data == {"workspace_id": "workspace-a"}


def test_schedule_system1_ingest_uses_manual_success_as_cooldown_anchor(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)

    manual_task = queue.enqueue(
        SYSTEM1_INGEST_TASK_NAME,
        workspace_id=None,
        data={"workspace_id": None},
        available_at=0.0,
        task_id="manual-success-anchor",
    )
    assert queue.claim_next(now=490.0) is not None
    queue.complete(manual_task.id, completed_at=500.0)

    now = 550.0
    for index in range(40):
        entry_time = now + index
        monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda current=entry_time: current)
        journal.record(f"note {index}", workspace_id="workspace-a")

    scheduled = schedule_system1_ingest(queue, journal, "workspace-a", now=now + 39.0)

    assert scheduled is not None
    assert scheduled.created is True
    assert scheduled.trigger == "system1_threshold_rate_limited"
    assert scheduled.task.available_at == 500.0 + SYSTEM1_AUTO_INGEST_RATE_LIMIT_SECONDS


def test_schedule_system1_ingest_respects_active_suppression_window(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:

    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)

    now = datetime(2026, 3, 17, 22, 15).astimezone().timestamp()
    monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda: now)
    journal.record("quiet-hours note", workspace_id="workspace-a")

    scheduled = schedule_system1_ingest(
        queue,
        journal,
        "workspace-a",
        now=now,
        suppression_config=IngestSuppressionConfig(
            enabled=True,
            windows=[IngestSuppressionWindow(start_hour=22, end_hour=6)],
        ),
    )

    assert scheduled is not None
    assert scheduled.trigger == "system1_debounce_suppressed"
    assert scheduled.task.available_at == pytest.approx(datetime(2026, 3, 18, 6, 0).astimezone().timestamp())


def test_schedule_system1_ingest_continuation_bypasses_slow_auto_gates_and_reuses_global_task(
    postgres_manager: PostgresConnectionManager,
    monkeypatch,
) -> None:

    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)

    recent_task = queue.enqueue(
        SYSTEM1_INGEST_TASK_NAME,
        workspace_id=None,
        data={"workspace_id": None},
        available_at=0.0,
        task_id="recent-completed-ingest-for-continuation",
    )
    assert queue.claim_next(now=90.0) is not None
    queue.complete(recent_task.id, completed_at=100.0)

    now = 1000.0
    monkeypatch.setattr("mcp_memory.storage.postgres_journal.time.time", lambda: now)
    journal.record("note 0", workspace_id="workspace-a")

    scheduled = schedule_system1_ingest(queue, journal, "workspace-a", now=now)

    assert scheduled is not None
    assert scheduled.trigger == "system1_debounce"
    assert scheduled.task.available_at == 4600.0

    continued = schedule_system1_ingest_continuation(queue, journal, "workspace-a", now=now + 5.0)

    assert continued is not None
    assert continued.created is False
    assert continued.task.id == scheduled.task.id
    assert continued.task.available_at == pytest.approx(now + 5.0)
    assert continued.task.data["trigger"] == "system1_backlog_continuation"
    assert queue.count_by_status() == {"completed": 1, "pending": 1}


def _continuation_after_a_successful_run(queue: PostgresTaskQueue, journal: PostgresSystem1Journal, *, now: float):
    finished = queue.enqueue(
        SYSTEM1_INGEST_TASK_NAME, workspace_id=None, data={}, available_at=0.0, task_id="finished-ingest"
    )
    assert queue.claim_next(now=now) is not None
    journal.record("backlog thought", workspace_id="workspace-a")
    assert schedule_system1_ingest(queue, journal, "workspace-a", now=now) is not None
    queue.complete(finished.id, completed_at=now)
    continued = schedule_system1_ingest_continuation(queue, journal, "workspace-a", now=now)
    assert continued is not None
    return continued


def test_a_recorded_thought_does_not_postpone_a_pending_backlog_continuation(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """
    The backlog stays due now, whether the thought arrived during the last run or after it.
    """
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)
    continued = _continuation_after_a_successful_run(queue, journal, now=1000.0)
    assert continued.task.available_at == pytest.approx(1000.0)

    for later in (1001.0, 1002.0):
        journal.record("newer thought", workspace_id="workspace-a")
        scheduled = schedule_system1_ingest(queue, journal, "workspace-a", now=later)

        assert scheduled is not None
        assert scheduled.task.id == continued.task.id
        assert scheduled.task.available_at == pytest.approx(1000.0)
        assert scheduled.task.data["trigger"] == "system1_backlog_continuation"


def test_a_suppression_window_still_holds_back_a_pending_continuation(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """
    A thought recorded in quiet hours moves the continuation to the end of the window.
    """
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)
    evening = datetime(2026, 3, 17, 21, 59).astimezone().timestamp()
    quiet = datetime(2026, 3, 17, 22, 15).astimezone().timestamp()
    _continuation_after_a_successful_run(queue, journal, now=evening)

    scheduled = schedule_system1_ingest(
        queue,
        journal,
        "workspace-a",
        now=quiet,
        suppression_config=IngestSuppressionConfig(
            enabled=True, windows=[IngestSuppressionWindow(start_hour=22, end_hour=6)]
        ),
    )

    assert scheduled is not None
    assert scheduled.task.available_at == pytest.approx(datetime(2026, 3, 18, 6, 0).astimezone().timestamp())
    assert scheduled.task.data["trigger"] == "system1_backlog_continuation_suppressed"


class _ContinuedBeforeUpdateQueue(PostgresTaskQueue):
    """Let a continuation land between a scheduler's read of the task and its write."""

    def __init__(self, manager: PostgresConnectionManager, journal: PostgresSystem1Journal) -> None:
        super().__init__(manager)
        self.other_writer = PostgresTaskQueue(manager)
        self.journal = journal

    def update_pending_task(self, task_id: str, **changes):
        schedule_system1_ingest_continuation(self.other_writer, self.journal, None, now=1000.0)
        return super().update_pending_task(task_id, **changes)


def test_a_stale_debounce_write_leaves_a_newer_continuation_alone(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """
    A thought recorded while the continuation is being scheduled cannot push it back.
    """
    journal = PostgresSystem1Journal(postgres_manager)
    queue = _ContinuedBeforeUpdateQueue(postgres_manager, journal)
    journal.record("first thought", workspace_id="workspace-a")
    assert schedule_system1_ingest(queue, journal, "workspace-a", now=900.0) is not None

    scheduled = schedule_system1_ingest(queue, journal, "workspace-a", now=999.0)

    assert scheduled is not None
    assert scheduled.trigger == "system1_backlog_continuation"
    assert scheduled.task.available_at == pytest.approx(1000.0)


class _ClaimedBeforeUpdateQueue(PostgresTaskQueue):
    """Let the worker claim the task between a scheduler's read of it and its write."""

    def update_pending_task(self, task_id: str, **changes):
        assert self.claim_next(now=10_000.0) is not None
        return super().update_pending_task(task_id, **changes)


@pytest.mark.parametrize("schedule", [schedule_system1_ingest, schedule_system1_ingest_continuation])
def test_a_task_claimed_during_scheduling_is_returned_as_it_is(
    postgres_manager: PostgresConnectionManager, schedule
) -> None:
    """
    The thought is already saved, so losing this race must not fail the recording.
    """
    journal = PostgresSystem1Journal(postgres_manager)
    queue = _ClaimedBeforeUpdateQueue(postgres_manager)
    journal.record("first thought", workspace_id="workspace-a")
    first = schedule_system1_ingest(queue, journal, "workspace-a", now=900.0)
    assert first is not None

    scheduled = schedule(queue, journal, "workspace-a", now=999.0)

    assert scheduled is not None
    assert (scheduled.task.id, scheduled.task.status) == (first.task.id, "running")
    assert scheduled.task.data["trigger"] == "system1_debounce"

