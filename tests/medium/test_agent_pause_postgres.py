from __future__ import annotations

import pytest

from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue

pytestmark = pytest.mark.medium


class TestPausedAgentClaiming:
    def test_paused_agent_task_is_skipped_while_another_agent_task_is_claimed(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """A paused agent's earlier pending task is not claimed; another agent's task is."""
        queue = PostgresTaskQueue(postgres_manager)
        queue.enqueue("paused-agent", available_at=1.0, task_id="paused-task")
        queue.enqueue("other-agent", available_at=2.0, task_id="other-task")
        queue.pause_agent("paused-agent")

        claimed = queue.claim_next(now=5.0)

        assert claimed is not None
        assert claimed.id == "other-task"
        assert queue.claim_next(now=5.0) is None
        assert queue.get_task("paused-task").status == "pending"

    def test_paused_agent_pending_task_keeps_its_schedule(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """Pausing leaves the pending task unchanged, so it can run on its original schedule."""
        queue = PostgresTaskQueue(postgres_manager)
        queue.enqueue("paused-agent", available_at=3.0, task_id="paused-task")
        queue.pause_agent("paused-agent")

        assert queue.claim_next(now=5.0) is None

        task = queue.get_task("paused-task")
        assert task.status == "pending"
        assert task.available_at == 3.0
        assert task.execution_epoch == 0

    def test_resumed_agent_task_is_claimable_at_its_original_time(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """Resuming makes the held pending task claimable without rescheduling it."""
        queue = PostgresTaskQueue(postgres_manager)
        queue.enqueue("paused-agent", available_at=3.0, task_id="paused-task")
        queue.pause_agent("paused-agent")
        queue.resume_agent("paused-agent")

        claimed = queue.claim_next(now=5.0)

        assert claimed is not None
        assert claimed.id == "paused-task"
        assert claimed.status == "running"

    def test_pausing_does_not_cancel_a_running_task(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """A run already in progress keeps running and is not marked for cancellation."""
        queue = PostgresTaskQueue(postgres_manager)
        queue.enqueue("paused-agent", available_at=1.0, task_id="running-task")
        assert queue.claim_next(now=2.0) is not None

        queue.pause_agent("paused-agent")

        task = queue.get_task("running-task")
        assert task.status == "running"
        assert task.cancellation_requested_at is None

    def test_pause_state_is_visible_to_a_new_queue_instance(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """A pause written by one queue instance holds claims made by a later instance."""
        PostgresTaskQueue(postgres_manager).pause_agent("paused-agent")
        later_queue = PostgresTaskQueue(postgres_manager)
        later_queue.enqueue("paused-agent", available_at=1.0, task_id="paused-task")

        assert later_queue.claim_next(now=5.0) is None
        assert [record.task_name for record in later_queue.list_paused_agents()] == ["paused-agent"]


class TestPauseOperations:
    def test_repeated_pause_reports_no_change_and_keeps_first_paused_at(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """Pausing twice reports the second call as a no-op and keeps the first pause time."""
        queue = PostgresTaskQueue(postgres_manager)

        assert queue.pause_agent("paused-agent") is True
        first_paused_at = queue.list_paused_agents()[0].paused_at
        assert queue.pause_agent("paused-agent") is False

        assert queue.list_paused_agents()[0].paused_at == first_paused_at

    def test_repeated_resume_reports_no_change(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """Resuming an agent that is not paused is a no-op rather than an error."""
        queue = PostgresTaskQueue(postgres_manager)
        queue.pause_agent("paused-agent")

        assert queue.resume_agent("paused-agent") is True
        assert queue.resume_agent("paused-agent") is False
        assert queue.list_paused_agents() == []

    def test_paused_agents_are_listed_by_name(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """Listing returns every paused agent in name order."""
        queue = PostgresTaskQueue(postgres_manager)
        queue.pause_agent("zeta-agent")
        queue.pause_agent("alpha-agent")

        assert [record.task_name for record in queue.list_paused_agents()] == ["alpha-agent", "zeta-agent"]

    def test_blank_agent_name_is_rejected(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """A blank agent name cannot be recorded as paused."""
        queue = PostgresTaskQueue(postgres_manager)

        with pytest.raises(ValueError, match="task_name is required"):
            queue.pause_agent("   ")
