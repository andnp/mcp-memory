from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest

from mcp_memory.config import PostgresStorageConfig
from mcp_memory.core.curation_models import CampaignHypothesis, CampaignRetrievalProblem
from mcp_memory.core.task_handlers.curator_support import (
    CuratorCandidateRequest,
    acquire_curator_candidates,
    curator_candidate_revision_token,
    select_curator_seed_batch,
)
from mcp_memory.curation_records import CandidateDisposition, CurationCandidateState
from mcp_memory.mutation_history import MutationActorKind
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_curation_store import PostgresCurationStore
from tests.support.curator_candidate_fixtures import BackendRepository, make_record, make_task

pytestmark = pytest.mark.medium


@pytest.fixture
def curation(postgres_storage_config: PostgresStorageConfig) -> Generator[PostgresCurationStore]:
    manager = PostgresConnectionManager(postgres_storage_config)
    try:
        yield PostgresCurationStore(manager)
    finally:
        manager.close()


def test_escalated_row_in_cooldown_is_excluded_from_every_route(curation) -> None:
    """Escalation no longer exempts a row from cooldown on the quality-signal route."""
    candidate_id = str(uuid4())
    record = make_record(candidate_id, updated_at="2020-01-01T00:00:00+00:00")
    repository = BackendRepository({
        "retrieval-quality": [],
        "cold-storage": [],
        "never-surfaced": [],
        "oversized/thin": [],
        "orphan/low-support": [],
        "quality-signal": [record],
        "seeded-random": [],
    })
    ctx: Any = SimpleNamespace(
        repository=repository,
        relational_search=None,
        db_manager=None,
        workspace_id=None,
        curation=curation,
        mutation_history=None,
    )
    curation.put_candidate_state(
        CurationCandidateState(
            memory_id=UUID(candidate_id),
            last_observed_revision_token=curator_candidate_revision_token(ctx, record),
            disposition=CandidateDisposition.ESCALATED,
            cooldown_until=datetime.now(UTC) + timedelta(hours=6),
            last_disposition_reason="retrieval_regression",
        )
    )

    assert select_curator_seed_batch(ctx, make_task("semantic"), seed_limit=1).records == []
    quality_batch = select_curator_seed_batch(ctx, make_task("quality-signal"), seed_limit=1)

    assert quality_batch.records == []


def test_explicit_goal_anchors_survive_suppression_into_planner_batch(curation) -> None:
    expected_id = uuid4()
    expected = make_record(str(expected_id), updated_at="2020-01-01T00:00:00+00:00")
    query_hit_id = uuid4()
    query_hit = make_record(str(query_hit_id), updated_at="2020-01-02T00:00:00+00:00")
    repository = BackendRepository({
        "cold-storage": [],
        "never-surfaced": [],
        "oversized/thin": [],
        "orphan/low-support": [],
        "quality-signal": [],
        "seeded-random": [],
    })
    repository.by_id.update({expected.id: expected, query_hit.id: query_hit})
    now = datetime.now(UTC)
    history = SimpleNamespace(
        list_events=lambda *, memory_id, limit: [
            SimpleNamespace(
                created_at=now - timedelta(minutes=5),
                actor_kind=MutationActorKind.USER,
                family="curator",
            )
        ]
    )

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
        curation=curation,
        mutation_history=history,
        db_manager=None,
        workspace_id=None,
    )
    curation.put_candidate_state(
        CurationCandidateState(
            memory_id=expected_id,
            last_observed_revision_token=curator_candidate_revision_token(ctx, expected),
            disposition=CandidateDisposition.COOLDOWN,
            cooldown_until=now + timedelta(hours=1),
        )
    )

    batch = acquire_curator_candidates(
        ctx,
        CuratorCandidateRequest(
            task_id="goal-cooldown-task",
            requested_strategy="cold-storage",
            limit=2,
            campaign_hypothesis=CampaignHypothesis(
                query="find the goal",
                retrieval_problem=CampaignRetrievalProblem.RETRIEVAL_QUALITY,
                expected_memory_ids=[expected_id],
            ),
        ),
    )

    assert [record.id for record in batch.records] == [expected.id, query_hit.id]


@pytest.mark.parametrize("suppression", ["cooldown", "recent-edit"])
def test_legacy_candidates_remain_filtered_during_acquisition(curation, suppression: str) -> None:
    candidate_id = uuid4()
    candidate = make_record(str(candidate_id), updated_at="2020-01-01T00:00:00+00:00")
    repository = BackendRepository({
        "cold-storage": [candidate],
        "never-surfaced": [],
        "oversized/thin": [],
        "orphan/low-support": [],
        "quality-signal": [],
        "seeded-random": [],
    })
    now = datetime.now(UTC)
    history = None
    ctx: Any = SimpleNamespace(
        repository=repository,
        relational_search=None,
        memory_retrieval=None,
        curation=curation,
        mutation_history=None,
        db_manager=None,
        workspace_id=None,
    )
    if suppression == "cooldown":
        curation.put_candidate_state(
            CurationCandidateState(
                memory_id=candidate_id,
                last_observed_revision_token=curator_candidate_revision_token(ctx, candidate),
                disposition=CandidateDisposition.COOLDOWN,
                cooldown_until=now + timedelta(hours=1),
            )
        )
    else:
        history = SimpleNamespace(
            list_events=lambda *, memory_id, limit: [
                SimpleNamespace(
                    created_at=now - timedelta(minutes=5),
                    actor_kind=MutationActorKind.USER,
                    family="curator",
                )
            ]
        )
    ctx.mutation_history = history

    batch = acquire_curator_candidates(
        ctx,
        CuratorCandidateRequest(
            task_id=f"legacy-{suppression}-task",
            requested_strategy="cold-storage",
            limit=1,
        ),
    )

    assert batch.records == []
