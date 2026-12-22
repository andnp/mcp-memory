from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from mcp_memory.core.task_results import TaskRunResult
from mcp_memory.core.tasks import TaskRecord
from mcp_memory.storage import postgres_task_queue as postgres_task_queue_module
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


class TestCancellationAndRunningTaskUpdates:
    def test_postgres_task_queue_can_cancel_pending_task(self, postgres_manager: PostgresConnectionManager) -> None:
        """Cancelling a pending task terminates it and records who cancelled it and why."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue("cancel-me", task_id="cancel-me")

        cancelled = queue.request_cancel(
            task.id,
            cancelled_by="cli",
            reason="operator_cancelled",
            requested_at=12.0,
        )

        assert cancelled.status == "cancelled"
        assert cancelled.cancelled_by == "cli"
        assert cancelled.cancellation_reason == "operator_cancelled"
        task_runs = queue.list_task_runs(task_name="cancel-me")
        assert [task_run.status for task_run in task_runs] == ["cancelled"]

    def test_postgres_task_queue_tracks_running_subprocess_and_finalizes_cancellation(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """A running task exposes its subprocess and request, and finalizing cancellation clears both."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue("cancel-running", task_id="cancel-running", available_at=0.0)

        assert queue.claim_next(now=5.0) is not None
        tracked = queue.set_running_process(task.id, subprocess_pid=9999, request_id="req-1", updated_at=6.0)
        requested = queue.request_cancel(task.id, cancelled_by="cli", reason="timeout triage", requested_at=7.0)
        cancelled = queue.finalize_cancellation(task.id, cancelled_at=8.0)

        assert tracked.subprocess_pid == 9999
        assert tracked.active_request_id == "req-1"
        assert requested.cancellation_requested_at == 7.0
        assert cancelled.status == "cancelled"
        assert cancelled.subprocess_pid is None
        assert cancelled.active_request_id is None
        assert cancelled.last_error == "timeout triage"

    def test_postgres_task_queue_touch_running_task_refreshes_updated_at(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """Touching a running task moves its heartbeat timestamp without changing its status."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue("touch-me", task_id="touch-me", available_at=0.0)

        assert queue.claim_next(now=5.0) is not None
        touched = queue.touch_running_task(task.id, updated_at=7.5)

        assert touched.status == "running"
        assert touched.updated_at == pytest.approx(7.5)

    def test_postgres_task_queue_extend_running_task_data_int_list_preserves_concurrent_updates(
        self,
        postgres_manager: PostgresConnectionManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Two writers extending the same list field both land, even when one is slowed mid-merge."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue("concurrent-data-merge", task_id="concurrent-data-merge")
        other_queue = PostgresTaskQueue(postgres_manager)

        first_decode_started = threading.Event()
        release_first_decode = threading.Event()
        original_decode = postgres_task_queue_module._decode_json_object
        decode_calls = 0
        decode_lock = threading.Lock()

        def controlled_decode(value: object) -> dict[str, Any]:
            nonlocal decode_calls
            with decode_lock:
                decode_calls += 1
                call_number = decode_calls
            if call_number == 1:
                first_decode_started.set()
                assert release_first_decode.wait(timeout=5.0)
            return original_decode(value)

        monkeypatch.setattr(postgres_task_queue_module, "_decode_json_object", controlled_decode)

        errors: list[BaseException] = []

        def write_values(target_queue: PostgresTaskQueue, values: list[int]) -> None:
            try:
                target_queue.extend_running_task_data_int_list(
                    task.id,
                    field_name="ingest_handled_entry_ids",
                    values=values,
                )
            except BaseException as exc:  # pragma: no cover - failure path captured in assertion
                errors.append(exc)

        first_writer = threading.Thread(target=write_values, args=(queue, [101]), name="first-writer")
        second_writer = threading.Thread(target=write_values, args=(other_queue, [202]), name="second-writer")

        first_writer.start()
        assert first_decode_started.wait(timeout=5.0)

        second_writer.start()
        time.sleep(0.05)
        release_first_decode.set()

        first_writer.join()
        second_writer.join()

        assert errors == []
        updated = queue.get_task(task.id)
        assert updated.data["ingest_handled_entry_ids"] == [101, 202]


class TestStaleRunningTaskRecovery:
    def test_postgres_task_queue_does_not_recover_dead_subprocess_before_stale_threshold(
        self,
        postgres_manager: PostgresConnectionManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A task whose subprocess died is left alone until it has been stale for the threshold."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue("pid-dead-task", task_id="pid-dead-task", available_at=0.0)

        assert queue.claim_next(now=950.0) is not None
        queue.set_running_process(task.id, subprocess_pid=9999, request_id="req-dead", updated_at=951.0)
        monkeypatch.setattr(postgres_task_queue_module, "_is_process_alive", lambda pid: False)

        recovered = queue.recover_abandoned_running_tasks(now=1000.0, stale_after_seconds=100.0)

        assert recovered == []
        running = queue.get_task(task.id)
        assert running.status == "running"
        assert running.subprocess_pid == 9999
        assert running.last_error is None

    def test_postgres_task_queue_fails_dead_stale_subprocess_task(
        self,
        postgres_manager: PostgresConnectionManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A stale task whose subprocess has exited is failed with the subprocess named in the error."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue("pid-dead-task", task_id="pid-dead-task", available_at=0.0)

        assert queue.claim_next(now=10.0) is not None
        queue.set_running_process(task.id, subprocess_pid=9999, request_id="req-dead", updated_at=12.0)
        monkeypatch.setattr(postgres_task_queue_module, "_is_process_alive", lambda pid: False)

        recovered = queue.recover_abandoned_running_tasks(now=1000.0, stale_after_seconds=300.0)

        assert [item.id for item in recovered] == [task.id]
        failed = queue.get_task(task.id)
        assert failed.status == "failed"
        assert failed.last_error == "Provider subprocess 9999 exited unexpectedly"

    def test_postgres_task_queue_retries_stale_task_without_provider_process(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """A stale task with no subprocess is requeued with a backoff and an abandonment reason."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue("pidless-task", task_id="pidless-task", available_at=0.0)

        assert queue.claim_next(now=10.0) is not None

        recovered = queue.recover_abandoned_running_tasks(now=1000.0, stale_after_seconds=300.0)

        assert [item.id for item in recovered] == [task.id]
        retried = queue.get_task(task.id)
        assert retried.status == "pending"
        assert retried.retries_count == 1
        assert retried.last_error == "Task was abandoned without an active provider subprocess"
        assert retried.available_at == pytest.approx(1005.0)

    def test_postgres_task_queue_recent_progress_prevents_dead_subprocess_recovery(
        self,
        postgres_manager: PostgresConnectionManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A recent heartbeat keeps a task alive even when its subprocess has died."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue("pid-dead-task", task_id="pid-heartbeat-task", available_at=0.0)

        assert queue.claim_next(now=10.0) is not None
        queue.set_running_process(task.id, subprocess_pid=9999, request_id="req-live", updated_at=12.0)
        queue.touch_running_task(task.id, updated_at=950.0)
        monkeypatch.setattr(postgres_task_queue_module, "_is_process_alive", lambda pid: False)

        recovered = queue.recover_abandoned_running_tasks(now=1000.0, stale_after_seconds=100.0)

        assert recovered == []
        running = queue.get_task(task.id)
        assert running.status == "running"
        assert running.updated_at == pytest.approx(950.0)

    def test_postgres_task_queue_cancels_dead_stale_subprocess_when_cancellation_requested(
        self,
        postgres_manager: PostgresConnectionManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A stale task with a dead subprocess and a pending cancellation finishes as cancelled."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue("pid-dead-task", task_id="pid-dead-task", available_at=0.0)

        assert queue.claim_next(now=10.0) is not None
        queue.set_running_process(task.id, subprocess_pid=9999, request_id="req-dead", updated_at=12.0)
        queue.request_cancel(task.id, cancelled_by="cli", reason="operator_cancelled", requested_at=20.0)
        monkeypatch.setattr(postgres_task_queue_module, "_is_process_alive", lambda pid: False)

        recovered = queue.recover_abandoned_running_tasks(now=1000.0, stale_after_seconds=300.0)

        assert [item.id for item in recovered] == [task.id]
        cancelled = queue.get_task(task.id)
        assert cancelled.status == "cancelled"
        assert cancelled.last_error == "operator_cancelled"
        assert cancelled.subprocess_pid is None

    def test_postgres_task_queue_retries_recovery_transition_after_transient_deadlock(
        self,
        postgres_manager: PostgresConnectionManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A recovery transition that hits a transient lock conflict is retried and still completes."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue("pid-dead-task", task_id="pid-dead-task-retry", available_at=0.0)

        assert queue.claim_next(now=10.0) is not None
        queue.set_running_process(task.id, subprocess_pid=9999, request_id="req-dead", updated_at=12.0)
        monkeypatch.setattr(postgres_task_queue_module, "_is_process_alive", lambda pid: False)

        attempts = 0
        original_fail_permanently = queue.fail_permanently

        def flaky_fail_permanently(
            task_id: str,
            error: str,
            failed_at: float | None = None,
            execution_epoch: int | None = None,
        ) -> TaskRecord:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("deadlock detected")
            return original_fail_permanently(task_id, error, failed_at=failed_at, execution_epoch=execution_epoch)

        monkeypatch.setattr(queue, "fail_permanently", flaky_fail_permanently)

        recovered = queue.recover_abandoned_running_tasks(now=1000.0, stale_after_seconds=300.0)

        assert attempts == 2
        assert [item.id for item in recovered] == [task.id]
        failed = queue.get_task(task.id)
        assert failed.status == "failed"
        assert failed.last_error == "Provider subprocess 9999 exited unexpectedly"


def test_postgres_task_queue_terminal_time_ignores_retry_attempts(postgres_manager: PostgresConnectionManager) -> None:
    """A retry attempt leaves the task open, so the last terminal run time stays at the last run that ended it."""
    queue = PostgresTaskQueue(postgres_manager)
    first = queue.enqueue("memory-curator", available_at=0.0, task_id="curator-first")
    assert queue.claim_next(now=1.0) is not None
    queue.complete(first.id, completed_at=2.0)
    second = queue.enqueue("memory-curator", available_at=0.0, task_id="curator-second")
    assert queue.claim_next(now=3.0) is not None
    queue.fail(second.id, "boom")

    summary = queue.summarize_task_runs(["memory-curator"])[0]

    assert summary.last_terminal_completed_at == 2.0
    assert summary.last_completed_at is not None
    assert summary.last_completed_at > 2.0


def test_postgres_task_queue_terminal_time_counts_permanent_failures(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """A permanently failed run is a terminal outcome for the last terminal run time."""
    queue = PostgresTaskQueue(postgres_manager)
    task = queue.enqueue("memory-curator", available_at=0.0, task_id="curator-failed")
    assert queue.claim_next(now=1.0) is not None
    queue.fail_permanently(task.id, "boom", failed_at=5.0)

    summary = queue.summarize_task_runs(["memory-curator"])[0]

    assert summary.last_terminal_completed_at == 5.0
