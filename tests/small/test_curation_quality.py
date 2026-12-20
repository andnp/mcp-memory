from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest

from mcp_memory.core.curation_evaluation import ReplayCase, ReplayResult, ReplaySnapshot, evaluate_query_replay
from mcp_memory.core.curation_models import (
    CampaignHypothesis,
    CampaignTargetMode,
)
from mcp_memory.core.curation_quality import (
    CurationQualityEvidence,
    CurationQualitySampler,
    _acceptance_met,
    _total_utility_delta,
)
from mcp_memory.curation_quality_store import _from_postgres_row
from mcp_memory.curation_records import (
    CurationCandidateState,
)
from tests.support.curation_quality_fixtures import SearchStub, make_run

pytestmark = pytest.mark.small


def test_quality_hydration_defaults_missing_acceptance_columns() -> None:
    run_id, action_id = uuid4(), uuid4()
    row = (
        str(run_id),
        str(action_id),
        "rewrite_memory",
        [],
        "policy",
        None,
        "no_query",
        [],
        [],
        None,
        None,
        None,
        None,
        datetime.now(UTC).isoformat(),
    )

    evidence = _from_postgres_row(row)

    assert evidence.retrieval_utility_delta is None
    assert evidence.acceptance_met is None
    assert evidence.neutral_reason is None


def test_quality_sampler_counts_net_positive_utility_as_useful_work() -> None:
    assert _total_utility_delta(
        retrieval=-0.0666666667,
        content=0.0,
        engagement=0.11,
    ) > 0.0


def test_quality_escalation_retries_candidate_cas_without_unconditional_write() -> None:
    """Do not overwrite a concurrent candidate update after CAS contention."""
    memory_id = uuid4()
    initial = CurationCandidateState(memory_id=memory_id, last_observed_revision_token="rev-1")
    cas_attempts: list[str | None] = []
    writes: list[CurationCandidateState] = []

    def get_candidate_state(_memory_id):
        return initial

    def compare_and_set(_memory_id, expected_token, _state):
        cas_attempts.append(expected_token)
        return None

    def put_candidate_state(state):
        writes.append(state)
        raise AssertionError("quality escalation bypassed candidate CAS")

    candidate_repository = SimpleNamespace(
        get_candidate_state=get_candidate_state,
        compare_and_set_candidate_state=compare_and_set,
        put_candidate_state=put_candidate_state,
    )
    sampler = CurationQualitySampler(
        quality_query=cast(Any, SimpleNamespace()),
        search=SearchStub([]),
        repository=cast(Any, SimpleNamespace()),
        candidate_repository=cast(Any, candidate_repository),
        clock=lambda: datetime(2026, 1, 1, tzinfo=UTC),
    )
    evidence = CurationQualityEvidence(
        run_id=uuid4(),
        action_id=uuid4(),
        operation="rewrite_memory",
        affected_memory_ids=[memory_id],
        policy_version="1",
        status="evaluated",
        retrieval_regression_count=1,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )

    sampler._escalate_quality_regression(
        make_run(),
        evidence,
        cast(Any, SimpleNamespace(affected_memory_ids=(memory_id,), evidence_id=None)),
    )

    assert cas_attempts == ["rev-1", "rev-1", "rev-1"]
    assert writes == []


@pytest.mark.parametrize(
    ("mode", "before", "after", "minimum", "expected"),
    [
        (CampaignTargetMode.RANK, ("noise", "wanted"), ("wanted",), 0.5, True),
        (CampaignTargetMode.RANK, ("wanted",), ("noise", "wanted"), 0.1, False),
        (CampaignTargetMode.TOP_K, ("noise", "noise-2", "wanted"), ("wanted",), 1.0, True),
        (CampaignTargetMode.TOP_K, ("wanted",), ("noise",), 0.1, False),
        (CampaignTargetMode.ZERO_RESULTS, (), ("wanted",), 1.0, True),
        (CampaignTargetMode.ZERO_RESULTS, ("wanted",), (), 0.1, False),
        (CampaignTargetMode.HEURISTIC, ("noise", "wanted"), ("wanted",), 0.5, True),
        (CampaignTargetMode.HEURISTIC, ("wanted",), ("noise", "wanted"), 0.1, False),
    ],
)
def test_campaign_acceptance_target_modes(
    mode: CampaignTargetMode,
    before: tuple[str, ...],
    after: tuple[str, ...],
    minimum: float,
    expected: bool,
) -> None:
    case = evaluate_query_replay(
        [
            ReplayCase(
                query_id="acceptance",
                intended_memory_ids=("wanted",),
                before=ReplaySnapshot(tuple(ReplayResult(value) for value in before)),
                after=ReplaySnapshot(tuple(ReplayResult(value) for value in after)),
                top_k=2,
            )
        ]
    ).cases[0]

    assert _acceptance_met(
        case,
        CampaignHypothesis(
            expected_memory_ids=[],
            target_mode=mode,
            minimum_improvement=minimum,
        ),
    ) is expected


