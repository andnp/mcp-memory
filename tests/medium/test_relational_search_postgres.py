from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import cast

import pytest
from searchkernel.runtime import clear_query_embedding_cache
from searchkernel.search.record_pipeline import RecordSearchOutcome

from mcp_memory.config import Config, SearchKernelConfig
from mcp_memory.core.search_ranking import RankingEngine
from mcp_memory.integrations.memory_retrieval import (
    build_search_execution_diagnostics,
)
from mcp_memory.relational.search import (
    RelationalMemorySearchService,
    SearchExecutionDiagnostics,
)
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository

pytestmark = pytest.mark.medium


@pytest.fixture(autouse=True)
def _clear_query_embedding_cache() -> Iterator[None]:
    clear_query_embedding_cache()
    yield
    clear_query_embedding_cache()


def test_core_ranking_engine_applies_authority_from_ranked_candidates(
    postgres_manager,
) -> None:
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    config = Config()
    engine = RankingEngine(config)
    authority = repository.create_memory(
        title="Auth decision",
        content="Authoritative auth decision.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    supporter = repository.create_memory(
        title="Auth plan",
        content="Depends on the auth decision.",
        memory_type="plan",
        workspace_ids=["workspace-alpha"],
    )
    assert authority is not None and supporter is not None
    repository.add_link(supporter.id, authority.id, "DEPENDS_ON")

    candidates = repository.get_ranking_candidates([authority.id, supporter.id])
    ranked = engine.rank_records(
        candidates,
        {authority.id: 0.04, supporter.id: 0.04},
        workspace_id="workspace-alpha",
    )

    scores = {record.id: score for record, score in ranked}
    assert scores[authority.id] > scores[supporter.id]
    assert config.search_ranking.authority_link_step > 0


def test_repository_keyword_candidates_hide_superseded_records(postgres_manager) -> None:
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    old_plan = repository.create_memory(
        title="Legacy auth rollout",
        content="Old auth rollout plan.",
        memory_type="plan",
        workspace_ids=["workspace-alpha"],
        tags=["auth"],
    )
    current_plan = repository.create_memory(
        title="Current auth rollout",
        content="Current auth rollout plan.",
        memory_type="plan",
        workspace_ids=["workspace-alpha"],
        tags=["auth"],
    )
    assert old_plan is not None and current_plan is not None
    repository.add_link(current_plan.id, old_plan.id, "SUPERSEDES")

    assert repository.search_keyword_memory_ids("auth rollout", limit=10) == [
        current_plan.id
    ]


def test_repository_keyword_candidates_normalize_punctuation(postgres_manager) -> None:
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    record = repository.create_memory(
        title="Auth rollout plan",
        content="Roll out auth for all services.",
        memory_type="plan",
        workspace_ids=["workspace-alpha"],
        tags=["auth", "rollout"],
    )
    assert record is not None

    ids = repository.search_keyword_memory_ids(
        'auth, rollout!!! "phase-1"',
        limit=10,
    )

    assert ids[0] == record.id


def test_service_search_filters_archived_records_by_default(postgres_manager) -> None:
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    service = RelationalMemorySearchService(repository, Config())
    active = repository.create_memory(
        title="Active architecture",
        content="Focused active architecture note.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    archived = repository.create_memory(
        title="Archived architecture",
        content="Archived architecture note.",
        memory_type="fact",
        status="archived",
        workspace_ids=["workspace-alpha"],
    )
    assert active is not None and archived is not None

    assert [
        result.memory_id
        for result in service.search_memories(
            "architecture",
            workspace_id="workspace-alpha",
            limit=10,
        )
    ] == [active.id]
    assert [
        result.memory_id
        for result in service.search_memories(
            "architecture",
            workspace_id="workspace-alpha",
            status="archived",
            limit=10,
        )
    ] == [archived.id]


def test_service_search_is_global_by_default_with_deterministic_workspace_boost(
    postgres_manager,
) -> None:
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    service = RelationalMemorySearchService(
        repository, Config(searchkernel=SearchKernelConfig(rerank_policy="disabled", rerank_budget=0))
    )
    timestamp = "2026-01-01T00:00:00+00:00"
    local = repository.create_memory(
        title="Shared workspace ranking topic",
        content="Shared workspace ranking topic.",
        summary="Shared workspace ranking topic.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
        created_at=timestamp,
        updated_at=timestamp,
    )
    cross_workspace = repository.create_memory(
        title="Shared workspace ranking topic",
        content="Shared workspace ranking topic.",
        summary="Shared workspace ranking topic.",
        memory_type="fact",
        workspace_ids=["workspace-beta"],
        created_at=timestamp,
        updated_at=timestamp,
    )
    assert local is not None and cross_workspace is not None

    first = service.search_memories(
        "shared workspace ranking topic",
        ranking_workspace_id="workspace-alpha",
        limit=2,
        side_effect_free=True,
    )
    second = service.search_memories(
        "shared workspace ranking topic",
        ranking_workspace_id="workspace-alpha",
        limit=2,
        side_effect_free=True,
    )
    beta_context = service.search_memories(
        "shared workspace ranking topic",
        ranking_workspace_id="workspace-beta",
        limit=2,
        side_effect_free=True,
    )

    assert [result.memory_id for result in first] == [local.id, cross_workspace.id]
    assert [result.memory_id for result in second] == [local.id, cross_workspace.id]
    assert [result.memory_id for result in beta_context] == [cross_workspace.id, local.id]


def test_service_search_explicit_workspace_filter_isolates_results(postgres_manager) -> None:
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    service = RelationalMemorySearchService(repository, Config())
    alpha = repository.create_memory(
        title="Filtered workspace topic",
        content="Filtered workspace topic.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    beta = repository.create_memory(
        title="Filtered workspace topic",
        content="Filtered workspace topic.",
        memory_type="fact",
        workspace_ids=["workspace-beta"],
    )
    assert alpha is not None and beta is not None

    results = service.search_memories(
        "filtered workspace topic",
        workspace_id="workspace-alpha",
        ranking_workspace_id="workspace-beta",
        limit=5,
        side_effect_free=True,
    )

    assert [result.memory_id for result in results] == [alpha.id]


def test_service_search_delegates_to_kernel_with_compatibility_payload(
    postgres_manager,
) -> None:
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    service = RelationalMemorySearchService(repository, Config())
    old_plan = repository.create_memory(
        title="Legacy auth plan",
        content="Old auth plan for workspace alpha.",
        summary="Old plan summary.",
        memory_type="plan",
        workspace_ids=["workspace-alpha"],
    )
    current_plan = repository.create_memory(
        title="Current auth plan",
        content="Current auth plan for workspace alpha.",
        summary="Current plan summary.",
        memory_type="plan",
        workspace_ids=["workspace-alpha"],
    )
    cross_workspace = repository.create_memory(
        title="Cross workspace auth fact",
        content="Shared auth fact for another workspace.",
        summary="Shared fact summary.",
        memory_type="fact",
        workspace_ids=["workspace-beta"],
    )
    assert old_plan is not None and current_plan is not None
    assert cross_workspace is not None
    repository.add_link(current_plan.id, old_plan.id, "SUPERSEDES")

    results = service.search_memories(
        "auth plan",
        workspace_id="workspace-alpha",
        limit=5,
    )

    assert [result.memory_id for result in results] == [current_plan.id]
    assert results[0].summary == "Current plan summary."
    assert results[0].workspace_ids == ["workspace-alpha"]
    assert results[0].ranking_debug is not None
    assert "provenance" in results[0].ranking_debug


def test_service_search_preserves_content_summary_fallback(postgres_manager) -> None:
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    service = RelationalMemorySearchService(repository, Config())
    record = repository.create_memory(
        title="Fallback summary memory",
        content=(
            "This memory has no formal summary. "
            "It should fall back to the content before the cutoff. "
            "Trailing details should not appear in the result."
        ),
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    assert record is not None
    assert repository.update_memory(record.id, summary="") is not None

    results = service.search_memories(
        "formal summary",
        workspace_id="workspace-alpha",
        limit=5,
    )

    assert results
    assert results[0].summary.startswith("This memory has no formal summary.")


def test_service_search_diagnostics_separate_final_duplicates(postgres_manager) -> None:
    """Report repeated final IDs separately from multi-lane provenance."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    service = RelationalMemorySearchService(repository, Config())
    record = SimpleNamespace(
        source_id="memory-a",
        storage_key="workspace:memory-a",
        title="Repeated result",
        body="Body",
        status=SimpleNamespace(value="active"),
        metadata={"memory_type": "fact", "workspace_ids": []},
    )
    results = [
        SimpleNamespace(
            record=record,
            record_id="memory-a",
            score=0.5,
            provenance=SimpleNamespace(
                strategies=("keyword", "vector"),
                to_dict=lambda: {"strategies": ["keyword", "vector"]},
            ),
        ),
        SimpleNamespace(
            record=record,
            record_id="memory-a",
            score=0.4,
            provenance=SimpleNamespace(
                strategies=("keyword",),
                to_dict=lambda: {"strategies": ["keyword"]},
            ),
        ),
    ]
    outcome = cast(
        RecordSearchOutcome,
        SimpleNamespace(
            results=results,
            candidate_count=2,
            stage_timings_ms={},
            candidate_counts={},
            diagnostics=(),
            cache_diagnostics=(),
            failures=(),
            missing_record_ids=(),
            degraded=False,
            trace=None,
        ),
    )
    diagnostic_payload = build_search_execution_diagnostics(
        outcome,
        workspace_id=None,
        ranking_workspace_id=None,
    )
    service._retrieval_facade.search_sync_with_diagnostics = cast(
        Callable[..., tuple[RecordSearchOutcome, SearchExecutionDiagnostics]],
        lambda *args, **kwargs: (outcome, diagnostic_payload),
    )

    mapped, diagnostics = service.search_memories_with_diagnostics(
        "repeated result",
        side_effect_free=True,
    )

    assert diagnostics.multi_lane_candidate_ids == ["memory-a"]
    assert diagnostics.duplicate_candidate_ids == []
    assert diagnostics.final_duplicate_ids == ["memory-a"]
    assert diagnostics.raw_lane_overlap_count is None
    assert diagnostics.to_payload()["duplicate_candidate_ids"] == []
    assert diagnostics.to_payload()["overlap"] == {
        "raw_lane_overlap_count": None,
        "multi_lane_result_count": 1,
        "final_duplicate_count": 1,
    }
    assert all(
        result.ranking_debug is not None
        and result.ranking_debug.get("final_duplicate") is True
        for result in mapped
    )


def test_service_search_diagnostics_expose_kernel_stage_timing(postgres_manager) -> None:
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    service = RelationalMemorySearchService(repository, Config())
    record = repository.create_memory(
        title="Kernel search note",
        content="Canonical kernel retrieval diagnostics.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    assert record is not None

    results, diagnostics = service.search_memories_with_diagnostics(
        "kernel retrieval",
        workspace_id="workspace-alpha",
        limit=5,
        debug=True,
    )

    assert results
    assert diagnostics.timing_ms["total"] >= 0.0
    assert diagnostics.to_payload()["semantic_candidate_strategy"] == "kernel"
    assert diagnostics.timing_ms["search"] >= 0.0


def test_service_search_diagnostics_describe_scope(postgres_manager) -> None:
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    service = RelationalMemorySearchService(repository, Config())
    record = repository.create_memory(
        title="Scope diagnostics note",
        content="Global and filtered searches expose their scope.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    assert record is not None

    _, global_diagnostics = service.search_memories_with_diagnostics(
        "scope diagnostics",
        ranking_workspace_id="workspace-alpha",
        debug=True,
    )
    _, filtered_diagnostics = service.search_memories_with_diagnostics(
        "scope diagnostics",
        workspace_id="workspace-alpha",
        ranking_workspace_id="workspace-beta",
        debug=True,
    )

    assert global_diagnostics.to_payload()["scope"] == {
        "mode": "global",
        "workspace_filter": None,
        "ranking_workspace_id": "workspace-alpha",
    }
    assert filtered_diagnostics.to_payload()["scope"] == {
        "mode": "filtered",
        "workspace_filter": "workspace-alpha",
        "ranking_workspace_id": "workspace-beta",
    }


def test_service_search_diagnostics_preserve_kernel_outcome_details(postgres_manager) -> None:
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    repository.create_memory(
        title="Kernel diagnostics note",
        content="A diagnostic result should preserve kernel cache and failure details.",
        memory_type="fact",
        workspace_ids=["workspace-a"],
    )
    service = RelationalMemorySearchService(
        repository, Config(searchkernel=SearchKernelConfig(rerank_policy="disabled", rerank_budget=0))
    )

    outcome = service._retrieval_facade.search_sync("diagnostic result")
    results, diagnostics = service.search_memories_with_diagnostics(
        "diagnostic result",
        workspace_id="workspace-a",
        debug=True,
    )

    assert results
    assert diagnostics.kernel_diagnostics == list(outcome.diagnostics)
    assert diagnostics.cache_diagnostics == list(outcome.cache_diagnostics)
    assert diagnostics.failure_count == len(outcome.failures)
    assert diagnostics.missing_record_count == len(outcome.missing_record_ids)
    assert diagnostics.degraded is outcome.degraded
    assert diagnostics.candidate_counts == {
        str(stage): int(count)
        for stage, count in outcome.candidate_counts.items()
    }
    assert diagnostics.to_payload()["candidate_counts"] == diagnostics.candidate_counts
    assert diagnostics.to_payload()["kernel_diagnostics"] == list(outcome.diagnostics)


@pytest.mark.parametrize(
    (
        "diagnostic",
        "degraded",
        "expected_count",
        "expected_rate",
        "expected_abstained",
    ),
    [
        (
            "semantic_abstention:semantic_candidates=1;"
            "semantic_only_candidates=1;rejected=0",
            False,
            0,
            0.0,
            False,
        ),
        (
            "semantic_abstention:semantic_candidates=1;"
            "semantic_only_candidates=1;rejected=1",
            False,
            1,
            1.0,
            True,
        ),
        (
            "semantic_abstention:semantic_candidates=1;"
            "semantic_only_candidates=0;rejected=0",
            False,
            0,
            None,
            False,
        ),
        (
            "semantic_abstention:semantic_candidates=2;"
            "semantic_only_candidates=2;rejected=1",
            True,
            1,
            0.5,
            None,
        ),
    ],
)
def test_service_search_diagnostics_expose_semantic_abstention(
    postgres_manager,
    diagnostic: str,
    degraded: bool,
    expected_count: int,
    expected_rate: float | None,
    expected_abstained: bool | None,
) -> None:
    """Map bounded outcome diagnostics to benchmark-safe semantic signals."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    service = RelationalMemorySearchService(repository, Config())
    outcome = cast(
        RecordSearchOutcome,
        SimpleNamespace(
            results=(),
            candidate_count=0,
            stage_timings_ms={},
            candidate_counts={},
            diagnostics=(diagnostic,),
            cache_diagnostics=(),
            failures=(RuntimeError("degraded"),) if degraded else (),
            missing_record_ids=(),
            degraded=degraded,
            trace=None,
        ),
    )
    diagnostic_payload = build_search_execution_diagnostics(
        outcome,
        workspace_id=None,
        ranking_workspace_id=None,
    )
    service._retrieval_facade.search_sync_with_diagnostics = cast(
        Callable[..., tuple[RecordSearchOutcome, SearchExecutionDiagnostics]],
        lambda *args, **kwargs: (outcome, diagnostic_payload),
    )

    _, diagnostics = service.search_memories_with_diagnostics(
        "semantic diagnostics",
        debug=True,
        side_effect_free=True,
    )

    assert diagnostics.semantic_abstention_count == expected_count
    assert diagnostics.semantic_abstention_rate == expected_rate
    assert diagnostics.semantic_abstained is expected_abstained
    assert diagnostics.to_payload()["semantic_abstention_count"] == expected_count
