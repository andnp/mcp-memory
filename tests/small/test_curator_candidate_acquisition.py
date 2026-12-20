from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from mcp_memory.core.curation_models import CampaignHypothesis, CampaignRetrievalProblem
from mcp_memory.core.task_handlers import curator_support
from mcp_memory.core.task_handlers.curator_support import (
    CuratorCandidateRequest,
    acquire_curator_candidates,
    retrieval_friction_flags,
    select_curator_seed_batch,
    select_curator_support_records,
)
from tests.support.curator_candidate_fixtures import BackendRepository, make_record, make_task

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
    )

    batch = select_curator_seed_batch(ctx, make_task("cold-storage"), seed_limit=1)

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


def test_curator_cold_storage_samples_only_long_quiet_memories(monkeypatch) -> None:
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
    )
    # The recency lane admits any recent record by design; blank it to isolate the cold-sampled lanes.
    monkeypatch.setattr(curator_support, "sort_recent_curator_candidates", lambda _candidates: [])

    batch = select_curator_seed_batch(ctx, make_task("cold-storage"), seed_limit=10)

    assert [record.id for record in batch.records] == ["cold-quiet"]


def test_curator_cold_storage_run_keeps_explicit_goal_records() -> None:
    expected_id = uuid4()
    expected = make_record(str(expected_id), updated_at=_days_ago(5))
    repository = BackendRepository({
        "retrieval-quality": [],
        "cold-storage": [make_record("cold-quiet", updated_at=_days_ago(90))],
        "never-surfaced": [],
        "oversized/thin": [],
        "orphan/low-support": [],
        "quality-signal": [],
        "seeded-random": [],
    })
    repository.by_id[expected.id] = expected
    ctx: Any = SimpleNamespace(
        repository=repository,
        relational_search=None,
        memory_retrieval=None,
        db_manager=None,
        workspace_id=None,
    )
    hypothesis = CampaignHypothesis(
        query="",
        retrieval_problem=CampaignRetrievalProblem.RETRIEVAL_QUALITY,
        expected_memory_ids=[expected_id],
    )

    batch = acquire_curator_candidates(
        ctx,
        CuratorCandidateRequest(
            task_id="goal-cold-task",
            requested_strategy="cold-storage",
            limit=5,
            campaign_hypothesis=hypothesis,
        ),
    )

    assert expected.id in [record.id for record in batch.records]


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


def test_support_uses_global_queries_and_keeps_adjacent_metadata() -> None:
    seed = make_record("seed", updated_at="2026-01-01T00:00:00+00:00", tags=["auth"])
    adjacent = make_record("adjacent", updated_at="2020-01-01T00:00:00+00:00")
    tagged = make_record("tagged", updated_at="2020-01-02T00:00:00+00:00", tags=["auth"])
    repository = BackendRepository({
        "cold-storage": [tagged],
        "never-surfaced": [],
        "oversized/thin": [],
        "orphan/low-support": [],
        "quality-signal": [],
        "seeded-random": [],
    })
    repository.by_id[adjacent.id] = adjacent
    setattr(repository, "get_links", lambda memory_id, direction="outgoing": (
        [SimpleNamespace(source_id=seed.id, target_id=adjacent.id)]
        if memory_id == seed.id and direction == "outgoing"
        else []
    ))
    ctx: Any = SimpleNamespace(
        repository=repository,
        relational_search=None,
        db_manager=None,
        workspace_id=None,
    )

    support = select_curator_support_records(ctx, make_task(), [seed], support_limit=2)

    assert {record.id for record in support} == {adjacent.id, tagged.id}
    assert all("workspace_id" not in call for call in repository.calls)
    assert {record.workspace_ids[0] for record in support} == {"workspace-other"}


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
    )

    batch = select_curator_seed_batch(ctx, make_task("semantic"), seed_limit=2)

    assert [record.id for record in batch.records] == [anchor.id]
    assert search_calls == []


def test_explicit_campaign_hypothesis_prioritizes_expected_and_query_hits() -> None:
    expected_id = uuid4()
    expected = make_record(str(expected_id), updated_at="2020-01-01T00:00:00+00:00")
    query_hit = make_record("query-hit", updated_at="2020-01-02T00:00:00+00:00")
    heuristic = make_record("heuristic", updated_at="2020-01-03T00:00:00+00:00")
    repository = BackendRepository({
        "cold-storage": [heuristic],
        "never-surfaced": [],
        "oversized/thin": [],
        "orphan/low-support": [],
        "quality-signal": [],
        "seeded-random": [],
    })
    repository.by_id.update({expected.id: expected, query_hit.id: query_hit})

    class RetrievalFacade:
        def search_sync(self, query: str, **kwargs: object) -> Any:
            assert query == "find the goal"
            return SimpleNamespace(
                results=[SimpleNamespace(record=SimpleNamespace(source_id=query_hit.id))]
            )

    ctx: Any = SimpleNamespace(
        repository=repository,
        relational_search=None,
        memory_retrieval=RetrievalFacade(),
        db_manager=None,
        workspace_id=None,
    )
    hypothesis = CampaignHypothesis(
        query="find the goal",
        retrieval_problem=CampaignRetrievalProblem.RETRIEVAL_QUALITY,
        expected_memory_ids=[expected_id],
    )

    batch = acquire_curator_candidates(
        ctx,
        CuratorCandidateRequest(
            task_id="goal-task",
            requested_strategy="cold-storage",
            limit=2,
            campaign_hypothesis=hypothesis,
        ),
    )

    assert [record.id for record in batch.records] == [expected.id, query_hit.id]


def test_legacy_campaign_hypothesis_keeps_heuristic_acquisition() -> None:
    heuristic = make_record("heuristic", updated_at="2020-01-01T00:00:00+00:00")
    repository = BackendRepository({
        "cold-storage": [heuristic],
        "never-surfaced": [],
        "oversized/thin": [],
        "orphan/low-support": [],
        "quality-signal": [],
        "seeded-random": [],
    })
    ctx: Any = SimpleNamespace(
        repository=repository,
        relational_search=None,
        memory_retrieval=None,
        db_manager=None,
        workspace_id=None,
    )

    batch = acquire_curator_candidates(
        ctx,
        CuratorCandidateRequest(
            task_id="legacy-task",
            requested_strategy="cold-storage",
            limit=1,
            campaign_hypothesis=CampaignHypothesis.legacy(),
        ),
    )

    assert [record.id for record in batch.records] == [heuristic.id]


def test_typed_candidate_service_matches_compatibility_wrapper_with_exclusions() -> None:
    first = make_record("first", updated_at="2020-01-01T00:00:00+00:00")
    second = make_record("second", updated_at="2020-01-02T00:00:00+00:00")
    repository = BackendRepository({
        "cold-storage": [first, second],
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
    )
    task = make_task("cold-storage")

    direct = acquire_curator_candidates(
        ctx,
        CuratorCandidateRequest(
            task_id=task.id,
            workspace_id=task.workspace_id,
            requested_strategy="cold-storage",
            limit=1,
            exclude_memory_ids=frozenset({first.id}),
        ),
    )
    compatibility = select_curator_seed_batch(
        ctx,
        task,
        seed_limit=1,
        exclude_memory_ids={first.id},
    )

    assert [record.id for record in direct.records] == [record.id for record in compatibility.records]
    assert direct.candidate_count == compatibility.candidate_count
    assert direct.strategy_used == compatibility.strategy_used
    assert direct.strategy_fallback_reason == compatibility.strategy_fallback_reason
    assert direct.records[0].id == second.id
    assert direct.candidate_count == 1
    assert direct.candidate_count == len(direct.records)
    assert {call["limit"] for call in repository.calls[:7]} == {2}
    assert {call["limit"] for call in repository.calls[7:]} == {50}


def test_legacy_task_record_handles_large_candidate_pool_without_oversized_records() -> None:
    records = [
        make_record(f"candidate-{index:02d}", updated_at=f"2020-01-{index + 1:02d}T00:00:00+00:00")
        for index in range(17)
    ]
    repository = BackendRepository({
        "cold-storage": records,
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
    )

    batch = select_curator_seed_batch(ctx, make_task("cold-storage"), seed_limit=1)

    assert len(batch.records) == 1


def test_legacy_task_limit_sizes_backend_queries_without_overriding_typed_limit() -> None:
    record = make_record("candidate", updated_at="2020-01-01T00:00:00+00:00")
    repository = BackendRepository({
        "cold-storage": [record],
        "never-surfaced": [],
        "oversized/thin": [],
        "orphan/low-support": [],
        "seeded-random": [],
    })
    ctx: Any = SimpleNamespace(
        repository=repository,
        relational_search=None,
        db_manager=None,
        workspace_id=None,
    )
    legacy_task = make_task("cold-storage")
    legacy_task.data["limit"] = 7

    select_curator_seed_batch(ctx, legacy_task, seed_limit=1)
    legacy_limits = {call["limit"] for call in repository.calls}
    repository.calls.clear()

    acquire_curator_candidates(
        ctx,
        CuratorCandidateRequest(
            task_id=legacy_task.id,
            requested_strategy="cold-storage",
            limit=1,
        ),
    )
    typed_limits = {call["limit"] for call in repository.calls}

    assert legacy_limits == {7}
    assert typed_limits == {1}
