from collections.abc import Iterator

import pytest
from searchkernel.runtime import clear_query_embedding_cache

from mcp_memory.config import Config, SearchKernelConfig
from mcp_memory.core.search_ranking import RankingEngine
from mcp_memory.relational.search import (
    RelationalMemorySearchService,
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
