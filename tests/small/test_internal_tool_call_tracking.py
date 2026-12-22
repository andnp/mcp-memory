from __future__ import annotations

import pytest

from mcp_memory.core.curator_evidence import begin_tool_call, finish_tool_call
from mcp_memory.core.task_handlers.agentic_tool_tracking import (
    validate_agentic_tool_tracking_snapshot,
)
from mcp_memory.internal_tool_call_tracking import (
    InternalToolCallSnapshot,
    InternalToolCallTracker,
)


def test_internal_tool_call_tracker_binds_session_and_counts_mutations() -> None:
    """Verify session-bound internal tool accounting for one task.

    This keeps curator metadata deterministic even when provider-reported tool stats are missing.
    """

    tracker = InternalToolCallTracker()
    tracker.reset_task("task-1", session_id="session-1")

    tracker.record_call(
        "internal_get_next_curator_batch",
        task_id="task-1",
        session_id="session-1",
        arguments={"task_id": "task-1", "memory_id": "memory-1"},
    )
    tracker.record_call("internal_update_memory_record", session_id="session-1")
    tracker.record_call("task_complete", session_id="session-1")

    snapshot = tracker.finalize_task("task-1")

    assert snapshot is not None
    assert snapshot.task_id == "task-1"
    assert snapshot.total_calls == 3
    assert snapshot.mutating_calls == 1
    assert snapshot.by_name == {
        "internal_get_next_curator_batch": 1,
        "internal_update_memory_record": 1,
        "task_complete": 1,
    }
    assert snapshot.tool_names_used == [
        "internal_get_next_curator_batch",
        "internal_update_memory_record",
        "task_complete",
    ]
    assert snapshot.tool_call_ledger[0] == {
        "sequence": 1,
        "tool_name": "internal_get_next_curator_batch",
        "kind": "read",
        "status": "success",
        "argument_keys": ["memory_id", "task_id"],
        "memory_ids": ["memory-1"],
    }


def test_internal_tool_call_tracker_does_not_count_failed_mutation() -> None:
    tracker = InternalToolCallTracker()
    tracker.reset_task("task-1")

    tracker.record_call(
        "internal_update_memory_record",
        task_id="task-1",
        success=False,
        arguments={"memory_id": "memory-1", "content": "secret"},
    )

    snapshot = tracker.finalize_task("task-1")

    assert snapshot is not None
    assert snapshot.total_calls == 1
    assert snapshot.mutating_calls == 0
    assert snapshot.tool_call_ledger == [
        {
            "sequence": 1,
            "tool_name": "internal_update_memory_record",
            "kind": "mutation",
            "status": "error",
            "argument_keys": ["content", "memory_id"],
            "memory_ids": ["memory-1"],
        }
    ]
    assert "secret" not in str(snapshot.tool_call_ledger)


def test_internal_tool_call_tracker_preserves_runtime_errors() -> None:
    """Record persistence failures separately from provider tool-call results."""
    tracker = InternalToolCallTracker()
    tracker.reset_task("task-1", session_id="session-1")

    tracker.record_runtime_error(
        "direct_mutation_evidence_persistence_failed", session_id="session-1"
    )
    snapshot = tracker.finalize_task("task-1")

    assert snapshot is not None
    assert snapshot.runtime_errors == ["direct_mutation_evidence_persistence_failed"]


def test_internal_tool_call_tracker_adds_execution_metadata_to_scoped_calls() -> None:
    tracker = InternalToolCallTracker()
    tracker.reset_task("task-1", session_id="session-1", execution_epoch=7)
    token = begin_tool_call()
    tracker.record_call("internal_peek_record", session_id="session-1")
    finish_tool_call(token)

    snapshot = tracker.finalize_task("task-1")

    assert snapshot is not None
    assert snapshot.tool_call_ledger[0] == {
        "sequence": 1,
        "tool_name": "internal_peek_record",
        "kind": "read",
        "status": "success",
        "argument_keys": [],
        "memory_ids": [],
        "call_id": snapshot.tool_call_ledger[0]["call_id"],
        "task_id": "task-1",
        "execution_epoch": 7,
        "session_id": "session-1",
    }


def test_internal_tool_call_tracker_falls_back_to_single_active_task() -> None:
    """Verify calls without session or task ids resolve to the sole tracked run.

    This preserves deterministic accounting for direct runtime tests and single-run execution paths.
    """

    tracker = InternalToolCallTracker()
    tracker.reset_task("task-1")

    resolved_task_id = tracker.record_call("internal_merge_memory_into_canonical")
    snapshot = tracker.finalize_task("task-1")

    assert resolved_task_id == "task-1"
    assert snapshot is not None
    assert snapshot.total_calls == 1
    assert snapshot.mutating_calls == 1
    assert snapshot.by_name == {"internal_merge_memory_into_canonical": 1}


def test_validate_agentic_tool_tracking_snapshot_accepts_finalized_ledger() -> None:
    tracker = InternalToolCallTracker()
    tracker.reset_task("task-1")
    tracker.record_call("internal_peek_record")
    tracker.record_call("internal_update_memory_record")

    snapshot = tracker.finalize_task("task-1")

    validation = validate_agentic_tool_tracking_snapshot(
        snapshot,
        allowed_tool_names=("internal_peek_record", "internal_update_memory_record"),
    )

    assert validation == {"valid": True, "issues": []}


def test_validate_agentic_tool_tracking_snapshot_reports_bounded_ledger_errors() -> None:
    snapshot = InternalToolCallSnapshot(
        task_id="task-1",
        total_calls=2,
        mutating_calls=0,
        tool_call_ledger=[
            {"sequence": 3, "tool_name": "internal_unknown", "kind": "read", "status": "pending"},
            {"sequence": 2, "tool_name": "internal_update_memory_record", "kind": "read", "status": "success"},
        ],
    )

    validation = validate_agentic_tool_tracking_snapshot(
        snapshot,
        allowed_tool_names=("internal_update_memory_record",),
    )

    assert validation["valid"] is False
    assert {issue["code"] for issue in validation["issues"]} == {
        "kind_mismatch",
        "mutation_count_mismatch",
        "status_invalid",
        "sequence_invalid",
        "tool_not_allowed",
    }


def test_validate_agentic_tool_tracking_snapshot_rejects_missing_snapshot() -> None:
    validation = validate_agentic_tool_tracking_snapshot(None, allowed_tool_names=())

    assert validation == {
        "valid": False,
        "issues": [{"code": "snapshot_missing", "message": "snapshot is missing"}],
    }


@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected_memory_ids"),
    [
        ("internal_update_memory_record", {"memory_id": "m1", "content": "rewritten"}, ["m1"]),
        ("internal_archive_memory_record", {"memory_id": "m1"}, ["m1"]),
        (
            "internal_split_memory_record",
            {"memory_id": "m1", "parts": [{"title": "part", "content": "body"}]},
            ["m1"],
        ),
        (
            "internal_merge_memory_into_canonical",
            {"canonical_memory_id": "canonical-1", "source_memory_id": "source-1"},
            ["canonical-1", "source-1"],
        ),
        ("internal_create_memory_link", {"source_id": "a", "target_id": "b", "link_type": "SUPPORTS"}, ["a", "b"]),
        ("internal_delete_memory_link", {"source_id": "a", "target_id": "b", "link_type": "SUPPORTS"}, ["a", "b"]),
    ],
)
def test_mutation_ledger_lists_every_memory_id_a_curator_mutation_names(
    tool_name: str,
    arguments: dict[str, object],
    expected_memory_ids: list[str],
) -> None:
    """Verify each curator mutation reports all memory ids in its arguments.

    A missed id leaves a mutated memory eligible for no-op cooldown.
    """

    tracker = InternalToolCallTracker()
    tracker.reset_task("task-ledger", session_id="session-ledger")
    tracker.record_call(
        tool_name,
        task_id="task-ledger",
        session_id="session-ledger",
        arguments=arguments,
    )

    snapshot = tracker.finalize_task("task-ledger")

    assert snapshot is not None
    assert snapshot.tool_call_ledger[0]["kind"] == "mutation"
    assert snapshot.tool_call_ledger[0]["memory_ids"] == expected_memory_ids
