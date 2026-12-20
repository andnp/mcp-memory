from __future__ import annotations

import pytest

from mcp_memory.core.task_results import TaskRunResult
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue


class TestClaimingOrderAndEpochs:
    def test_postgres_task_queue_enqueue_and_claim_order(self, postgres_manager: PostgresConnectionManager) -> None:
        """Claims pick the earliest available task and leave not-yet-available tasks pending."""
        queue = PostgresTaskQueue(postgres_manager)

        late = queue.enqueue(
            "late-task",
            priority=50,
            available_at=20.0,
            task_id="late-task",
        )
        early = queue.enqueue(
            "early-task",
            data={"kind": "ingest"},
            workspace_id="workspace-a",
            priority=10,
            available_at=10.0,
            task_id="early-task",
        )

        claimed = queue.claim_next(now=15.0)

        assert claimed is not None
        assert claimed.id == early.id
        assert claimed.task_name == "early-task"
        assert claimed.data == {"kind": "ingest"}
        assert claimed.workspace_id == "workspace-a"
        assert claimed.status == "running"
        assert claimed.execution_epoch == 1
        assert claimed.claimed_at == 15.0
        assert queue.claim_next(now=15.0) is None

        untouched = queue.get_task(late.id)
        assert untouched.status == "pending"
        assert untouched.execution_epoch == 0
        assert untouched.available_at == 20.0

    def test_postgres_task_queue_rejects_stale_execution_epoch_updates(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """Updates carrying an execution epoch from a superseded claim are rejected."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue("stale-epoch-task", task_id="stale-epoch-task", available_at=0.0, max_retries=3)

        first_claim = queue.claim_next(now=1.0)
        assert first_claim is not None
        queue.fail(
            task.id,
            "retry me",
            failed_at=2.0,
            retry_delay_seconds=0.0,
            execution_epoch=first_claim.execution_epoch,
        )

        second_claim = queue.claim_next(now=3.0)
        assert second_claim is not None
        assert second_claim.execution_epoch == 2

        with pytest.raises(ValueError, match="execution epoch 1"):
            queue.touch_running_task(task.id, updated_at=4.0, execution_epoch=1)

        with pytest.raises(ValueError, match="execution epoch 1"):
            queue.complete(task.id, completed_at=5.0, execution_epoch=1)

        running = queue.get_task(task.id)
        assert running.status == "running"
        assert running.execution_epoch == 2

    def test_postgres_task_queue_claim_next_can_filter_by_workspace(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """A workspace-scoped claim ignores ready tasks belonging to other workspaces."""
        queue = PostgresTaskQueue(postgres_manager)

        task_a = queue.enqueue(
            "workspace-a-task",
            workspace_id="workspace-a",
            available_at=0.0,
            task_id="workspace-a-task",
        )
        task_b = queue.enqueue(
            "workspace-b-task",
            workspace_id="workspace-b",
            available_at=0.0,
            task_id="workspace-b-task",
        )

        claimed = queue.claim_next(now=1.0, workspace_id="workspace-a")

        assert claimed is not None
        assert claimed.id == task_a.id
        assert queue.get_task(task_b.id).status == "pending"


class TestTerminalTransitionsAndReporting:
    def test_postgres_task_queue_complete_marks_terminal_state(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """Completing a claimed task records the terminal state and a run with its duration."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue(
            "complete-me",
            available_at=20.0,
            task_id="complete-me",
        )

        claimed = queue.claim_next(now=25.0)
        completed = queue.complete(task.id, completed_at=30.0)

        assert claimed is not None
        assert completed.status == "completed"
        assert completed.completed_at == 30.0
        assert completed.last_error is None
        assert queue.count_by_status() == {"completed": 1}
        task_runs = queue.list_task_runs(task_name="complete-me")
        assert len(task_runs) == 1
        assert task_runs[0].status == "completed"
        assert task_runs[0].duration_seconds == 5.0
        assert isinstance(task_runs[0].result, TaskRunResult)
        assert task_runs[0].result.copy() == {}

    def test_postgres_task_queue_fail_requeues_before_dead_letter(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """A failed attempt returns to pending with a backoff and is not claimable until it elapses."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue(
            "retry-me",
            max_retries=3,
            available_at=10.0,
            task_id="retry-me",
        )

        first_claim = queue.claim_next(now=10.0)
        failed = queue.fail(task.id, "temporary failure", retry_delay_seconds=5.0, failed_at=12.0)

        assert first_claim is not None
        assert failed.status == "pending"
        assert failed.retries_count == 1
        assert failed.available_at == 17.0
        assert failed.last_error == "temporary failure"
        assert queue.claim_next(now=16.0) is None

        second_claim = queue.claim_next(now=17.0)
        assert second_claim is not None
        assert second_claim.id == task.id
        assert second_claim.status == "running"
        assert second_claim.last_error is None

    def test_postgres_task_queue_fail_transitions_to_dead_letter_at_retry_limit(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """A task that keeps failing is dead-lettered once its retry budget is spent."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue(
            "poison-pill",
            max_retries=2,
            available_at=5.0,
            task_id="poison-pill",
        )

        assert queue.claim_next(now=5.0) is not None
        retried = queue.fail(task.id, "first failure", failed_at=6.0)
        assert retried.status == "pending"

        assert queue.claim_next(now=6.0) is not None
        dead_letter = queue.fail(task.id, "second failure", failed_at=7.0)

        assert dead_letter.status == "failed"
        assert dead_letter.retries_count == 2
        assert dead_letter.completed_at == 7.0
        assert dead_letter.last_error == "second failure"
        assert queue.count_by_status() == {"failed": 1}
        task_runs = queue.list_task_runs(task_name="poison-pill")
        assert [task_run.status for task_run in task_runs] == ["failed", "retry"]

    def test_postgres_task_queue_rejects_completion_for_non_running_task(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """Only a running task can be completed; a pending one is rejected."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue("idle-task", task_id="idle-task")

        with pytest.raises(ValueError, match="not running"):
            queue.complete(task.id)

    def test_postgres_task_queue_summarize_task_runs_aggregates_status_and_compression(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """Run summaries aggregate duration and compressed-line totals from the run result."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue(
            "sample-task",
            workspace_id="workspace-a",
            available_at=10.0,
            task_id="sample-task-1",
        )

        assert queue.claim_next(now=10.0) is not None
        queue.complete(task.id, completed_at=14.0, run_result={"lines_compressed": 7})

        summary = queue.summarize_task_runs(["sample-task"], workspace_id="workspace-a")[0]

        assert summary.task_name == "sample-task"
        assert summary.total_runs == 1
        assert summary.completed_runs == 1
        assert summary.failed_runs == 0
        assert summary.retry_runs == 0
        assert summary.avg_duration_seconds == 4.0
        assert summary.total_lines_compressed == 7
        assert isinstance(summary.last_result, TaskRunResult)
        assert summary.last_result.summary == "lines_compressed=7"
