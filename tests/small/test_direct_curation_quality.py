from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.curation_direct_mcp import (
    _direct_quality_run,
    _persist_direct_quality_run,
)
from mcp_memory.core.curation_quality import CurationQualitySampler
from mcp_memory.core.curation_quality_clusters import evaluate_cluster_utility
from mcp_memory.core.curation_quality_consistency import assess_replay_consistency
from mcp_memory.core.curation_quality_inputs import (
    CurationQualityMutation,
    direct_action_id,
    mutations_from_direct_evidence,
)
from mcp_memory.core.curation_quality_policy import (
    QualityOutcome,
    classify_quality_outcome,
)
from mcp_memory.core.curation_quality_structural import evaluate_structural_mutation
from mcp_memory.curation_quality_store import SQLiteCurationQualityStore
from tests.support.direct_quality_fixtures import (
    DirectSearchStub,
    EvidenceRepository,
    make_direct_evidence,
    make_direct_task,
    make_run_stub,
)

pytestmark = pytest.mark.small


class _RacingCurationRepository:
    def __init__(self) -> None:
        self.run = None

    def get_run(self, run_id):
        if self.run is not None and self.run.run_id == run_id:
            return self.run
        return None

    def create_run(self, run):
        self.run = run
        raise RuntimeError("simulated concurrent insert")


def test_direct_quality_run_recovers_from_concurrent_insert() -> None:
    repository = _RacingCurationRepository()
    run = _direct_quality_run(make_direct_task())
    context = ApplicationContext(curation=repository)

    persisted = _persist_direct_quality_run(context, run)

    assert persisted == run


def test_direct_quality_run_preserves_uuid_task_execution_identity() -> None:
    """Carry UUID task identity and execution epoch into the durable quality run."""
    task = make_direct_task()
    task.id = str(uuid4())

    run = _direct_quality_run(task)

    assert str(run.task_id) == task.id
    assert run.execution_epoch == task.execution_epoch


def test_direct_evidence_bridges_to_stable_action_identity() -> None:
    """Derive one stable action ID from the persisted direct evidence ID."""
    mutation = mutations_from_direct_evidence(make_direct_evidence())

    assert mutation.action_identity_required is True
    assert mutation.evidence_id == "evidence-1"
    assert mutation.mutation_id == direct_action_id("evidence-1")


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"index_lag": True}, "index_lag"),
        ({"unrelated_write_count": 1}, "unrelated_writes"),
        ({"write_pollution": True}, "write_pollution"),
        ({"replay_complete": False}, "incomplete_replay"),
    ],
)
def test_consistency_faults_are_explicit(kwargs, expected: str) -> None:
    parameters = {
        "before_context": {"status": "active"},
        "after_context": {"status": "active"},
        "before_epochs": {"keyword": 4},
        "after_epochs": {"keyword": 3},
        "replay_complete": True,
    }
    parameters.update(kwargs)
    assessment = assess_replay_consistency(
        **parameters,
    )

    assert assessment.verified is False
    assert expected in assessment.flags


def test_cluster_utility_rewards_duplicate_removal() -> None:
    utility = evaluate_cluster_utility(
        before_ids=("canonical", "duplicate", "other"),
        after_ids=("canonical", "other"),
        clusters=(("canonical", "duplicate"),),
        top_k=3,
    )

    assert utility.duplicate_density_after < utility.duplicate_density_before
    assert utility.delta > 0


@pytest.mark.parametrize(
    ("operation", "deltas", "verified"),
    [
        ("create_link", ({"kind": "link", "after_exists": True},), True),
        ("remove_link", ({"kind": "link", "after_exists": False},), True),
        ("archive_memory", ({"kind": "record", "transition": "archived", "after_exists": True},), True),
        ("delete_memory", ({"kind": "record", "after_exists": False},), True),
        ("reconcile_dangling_links", ({"kind": "link", "after_exists": False},), True),
        ("delete_memory", ({"kind": "record", "after_exists": True},), False),
    ],
)
def test_structural_postconditions(operation, deltas, verified) -> None:
    assert evaluate_structural_mutation(operation, deltas).verified is verified


@pytest.mark.parametrize(
    ("content_delta", "expected"),
    [
        (0.25, QualityOutcome.VERIFIED_ONLY),
        (0.0, QualityOutcome.NEUTRAL),
        (-0.25, QualityOutcome.REGRESSED),
        (None, QualityOutcome.UNOBSERVED),
    ],
)
def test_content_quality_without_trusted_replay_has_no_productive_retrieval_credit(
    content_delta: float | None,
    expected: QualityOutcome,
) -> None:
    """Apply the explicit disposition policy when retrieval observation is absent."""
    assert classify_quality_outcome(
        mutation_verified=True,
        query_trusted=False,
        consistency_verified=True,
        structural_only=False,
        utility_delta=None,
        quality_observed=False,
        content_quality_delta=content_delta,
    ) is expected


def test_trusted_direct_query_can_be_productive(db_manager) -> None:
    now = datetime.now(UTC)
    memory_id = uuid4()
    other_id = uuid4()
    connection = db_manager.get_connection()
    connection.executemany(
        """
        INSERT INTO memories (id, title, content, type, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (str(memory_id), "target", "target", "fact", now.isoformat(), now.isoformat()),
            (str(other_id), "other", "other", "fact", now.isoformat(), now.isoformat()),
        ],
    )
    connection.execute(
        """
        INSERT INTO memory_tool_events (
            invocation_id, caller_kind, event_kind, memory_id, query_text,
            result_rank, result_count, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "direct-query",
            "operator",
            "search",
            str(memory_id),
            "durable target",
            2,
            2,
            (now - timedelta(minutes=1)).timestamp(),
        ),
    )
    connection.execute(
        """
        INSERT INTO memory_tool_events (
            invocation_id, caller_kind, event_kind, memory_id, query_text,
            result_rank, result_count, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "direct-query",
            "operator",
            "search",
            str(other_id),
            "durable target",
            1,
            2,
            (now - timedelta(minutes=1)).timestamp(),
        ),
    )
    connection.commit()
    mutation = CurationQualityMutation(
        mutation_id=uuid4(),
        operation="rewrite_memory",
        affected_memory_ids=(memory_id,),
        applied=True,
        verified=True,
        evidence_id="direct-evidence",
        applied_at=now,
    )
    repository = EvidenceRepository()
    sampler = CurationQualitySampler(
        quality_query=SQLiteCurationQualityStore(db_manager),
        search=DirectSearchStub([SimpleNamespace(record=SimpleNamespace(id=memory_id))]),
        repository=cast(Any, repository),
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(run=cast(Any, make_run_stub()), mutations=[mutation])

    assert evidence[0].status == QualityOutcome.PRODUCTIVE.value
    assert evidence[0].engagement_evidence["query_provenance"] == "real_user_search"
    assert evidence[0].retrieval_utility_delta is not None
