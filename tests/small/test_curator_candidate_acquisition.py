from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from mcp_memory.core.task_handlers.curator_gather import select_curator_anchor
from mcp_memory.core.task_handlers.curator_support import (
    retrieval_friction_flags,
)
from tests.support.curator_candidate_fixtures import BackendRepository, ProtectionHistory, make_record, make_task

pytestmark = pytest.mark.small


def test_seed_uses_global_bounded_queries_without_task_workspace_filter() -> None:
    old_record = make_record("old-global-record", updated_at="2020-01-01T00:00:00+00:00")
    repository = BackendRepository({
        "retrieval-quality": [],
        "cold-storage": [old_record],
        "never-surfaced": [],
        "oversized/thin": [],
        "orphan/low-support": [],
        "quality-signal": [],
        "seeded-random": [],
    })
    ctx: Any = SimpleNamespace(
        repository=repository,
        relational_search=None,
        db_manager=None,
        workspace_id=None,
        mutation_history=ProtectionHistory(),
    )

    batch = select_curator_anchor(ctx, make_task("cold-storage"))

    assert [record.id for record in batch.records] == [old_record.id]
    assert {call["strategy"] for call in repository.calls} == {
        "cold-storage",
        "never-surfaced",
        "oversized/thin",
        "orphan/low-support",
        "quality-signal",
        "retrieval-quality",
        "seeded-random",
    }
    assert all("workspace_id" not in call for call in repository.calls)
    assert all(call["seed"] == "curator-whole-corpus-task" for call in repository.calls)
    assert batch.records[0].workspace_ids == ["workspace-other"]


def _days_ago(days: int) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).isoformat()


def test_curator_cold_storage_anchors_only_a_long_quiet_memory() -> None:
    quiet = make_record("cold-quiet", updated_at=_days_ago(90))
    accessed = replace(make_record("cold-accessed", updated_at=_days_ago(90)), last_accessed_at=_days_ago(3))
    surfaced = replace(make_record("cold-surfaced", updated_at=_days_ago(90)), last_surfaced_at=_days_ago(3))
    young = make_record("cold-young", updated_at=_days_ago(5))
    repository = BackendRepository({
        "retrieval-quality": [],
        "cold-storage": [accessed, surfaced, young, quiet],
        "never-surfaced": [],
        "oversized/thin": [],
        "orphan/low-support": [],
        "quality-signal": [],
        "seeded-random": [],
    })
    ctx: Any = SimpleNamespace(
        repository=repository,
        relational_search=None,
        db_manager=None,
        workspace_id=None,
        mutation_history=ProtectionHistory(),
    )
    batch = select_curator_anchor(ctx, make_task("cold-storage"))

    assert [record.id for record in batch.records] == ["cold-quiet"]


def test_retrieval_friction_flags_match_generic_summary_forms() -> None:
    covers = make_record(
        "covers-summary",
        updated_at="2026-01-01T00:00:00+00:00",
        summary="Covers a broad thing.",
    )
    added = make_record(
        "added-summary",
        updated_at="2026-01-01T00:00:00+00:00",
        summary="Added a broad thing.",
    )

    assert "generic_summary" in retrieval_friction_flags(covers)
    assert "generic_summary" in retrieval_friction_flags(added)


def test_retrieval_friction_flags_mark_raw_ingress_quality() -> None:
    record = make_record(
        "raw-ingress",
        updated_at="2026-01-01T00:00:00+00:00",
        content="x" * 1_601,
        tags=["specific"],
        memory_type="observation",
        metadata={"created_via_ingest": True},
    )

    assert "raw_ingress" in retrieval_friction_flags(record)


def test_retrieval_friction_flags_low_conversion_high_exposure() -> None:
    record = make_record(
        "low-conversion",
        updated_at="2026-01-01T00:00:00+00:00",
        metadata={
            "retrieval_engagement": {
                "search_count": 6,
                "converted_search_count": 1,
            }
        },
    )

    assert "low_read_conversion" in retrieval_friction_flags(record)


def test_retrieval_friction_flags_mark_dated_work_logs() -> None:
    record = make_record(
        "dated-log",
        updated_at="2026-01-01T00:00:00+00:00",
        memory_type="journal",
        title="2026-01-15 work log",
        content="Worked on the migration and recorded the progress update.",
    )

    assert "dated_work_log" in retrieval_friction_flags(record)


def test_retrieval_friction_flags_preserve_durable_date_context() -> None:
    record = make_record(
        "durable-date",
        updated_at="2026-01-01T00:00:00+00:00",
        title="2026-01-15 release deadline",
        content="The release deadline is 2026-01-15; this is a durable planning constraint.",
    )

    assert "dated_work_log" not in retrieval_friction_flags(record)


def test_retrieval_friction_flags_mark_status_execution_and_mixed_content() -> None:
    record = make_record(
        "mixed-status",
        updated_at="2026-01-01T00:00:00+00:00",
        content="Decision: keep the boundary. Completed the migration after debugging; ran tests with a temporary workaround.",
    )

    flags = retrieval_friction_flags(record)
    assert "task_completion_residue" in flags
    assert "transient_execution_detail" in flags
    assert "mixed_durability_content" in flags


def test_semantic_candidates_do_not_prefetch_remote_search() -> None:
    anchor = make_record("semantic-anchor", updated_at="2026-01-01T00:00:00+00:00")
    repository = BackendRepository({
        "cold-storage": [],
        "never-surfaced": [],
        "oversized/thin": [],
        "orphan/low-support": [],
        "quality-signal": [],
        "seeded-random": [anchor],
    })
    search_calls: list[dict[str, object]] = []

    class RetrievalFacade:
        def search_sync(self, query: str, **kwargs: object) -> Any:
            search_calls.append({"query": query, **kwargs})
            return SimpleNamespace(results=[])

    ctx: Any = SimpleNamespace(
        repository=repository,
        relational_search=None,
        memory_retrieval=RetrievalFacade(),
        db_manager=None,
        workspace_id=None,
        mutation_history=ProtectionHistory(),
    )

    batch = select_curator_anchor(ctx, make_task("semantic"))

    assert [record.id for record in batch.records] == [anchor.id]
    assert search_calls == []
