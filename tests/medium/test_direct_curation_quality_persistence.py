from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest

from mcp_memory.config import PostgresStorageConfig
from mcp_memory.context import ApplicationContext
from mcp_memory.core.curation_direct_mcp import _direct_quality_run, _evaluate_direct_quality
from mcp_memory.core.curation_models import CurationRunOutcome
from mcp_memory.core.curation_quality import CurationQualityEvidence, CurationQualitySampler
from mcp_memory.core.curation_quality_inputs import CurationQualityMutation
from mcp_memory.core.curation_quality_policy import QualityOutcome, should_escalate_quality
from mcp_memory.curation_quality_store import PostgresCurationQualityStore
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_curation_store import PostgresCurationStore
from tests.support.direct_quality_fixtures import (
    DirectSearchStub,
    EvidenceRepository,
    make_direct_evidence,
    make_direct_task,
    make_run_stub,
)

pytestmark = pytest.mark.medium


@pytest.fixture
def pg(postgres_storage_config: PostgresStorageConfig) -> Generator[PostgresConnectionManager]:
    manager = PostgresConnectionManager(postgres_storage_config)
    try:
        yield manager
    finally:
        manager.close()


def _mutation(*, outcome: str = "applied_verified", operation: str = "rewrite_memory") -> CurationQualityMutation:
    memory_id = uuid4()
    return CurationQualityMutation(
        mutation_id=uuid4(),
        operation=operation,
        affected_memory_ids=(memory_id,),
        applied=True,
        verified=outcome == "applied_verified",
        evidence_id="direct-evidence",
        applied_at=datetime.now(UTC),
    )


def test_direct_quality_uses_durable_repository(pg: PostgresConnectionManager) -> None:
    """Direct quality observations survive through the Postgres repository."""
    quality_store = PostgresCurationQualityStore(pg)
    ctx = ApplicationContext(
        db_manager=pg,
        repository=cast(Any, DirectSearchStub()),
        curation=PostgresCurationStore(pg),
        curation_quality=quality_store,
    )
    task = make_direct_task()
    run = _direct_quality_run(task)

    evaluation = _evaluate_direct_quality(
        ctx,
        task,
        [make_direct_evidence()],
        campaign_hypothesis=None,
    )

    assert evaluation.status == "recorded"
    assert len(evaluation.evidence) == 1
    persisted = PostgresCurationStore(pg).get_run(run.run_id)
    assert persisted is not None
    assert persisted.state.value == "terminal"
    stored = quality_store.list_quality_evidence(run_id=_direct_quality_run(task).run_id)
    assert len(stored) == 1
    assert stored[0].action_id == evaluation.evidence[0].action_id


def test_direct_quality_reports_missing_repository(pg: PostgresConnectionManager) -> None:
    """Missing quality storage is explicit instead of empty success."""
    ctx = ApplicationContext(db_manager=pg, repository=cast(Any, DirectSearchStub()))

    evaluation = _evaluate_direct_quality(
        ctx,
        make_direct_task(),
        [make_direct_evidence()],
        campaign_hypothesis=None,
    )

    assert evaluation.evidence == ()
    assert evaluation.status == "unavailable"
    assert evaluation.reason == "quality_repository_unavailable"
    assert evaluation.run_outcome is CurationRunOutcome.APPLIED


def test_direct_quality_persists_regression_without_rejecting_run(
    monkeypatch: pytest.MonkeyPatch,
    pg: PostgresConnectionManager,
) -> None:
    """Keep quality regression evidence separate from curator execution outcome."""
    task = make_direct_task()
    run = _direct_quality_run(task)
    evidence = CurationQualityEvidence(
        run_id=run.run_id,
        action_id=uuid4(),
        operation="rewrite_memory",
        policy_version="direct-quality-v1",
        status=QualityOutcome.REGRESSED.value,
        wave_status="rejected",
        created_at=datetime.now(UTC),
    )
    monkeypatch.setattr(
        CurationQualitySampler,
        "evaluate",
        lambda _self, **_kwargs: (evidence,),
    )
    ctx = ApplicationContext(
        db_manager=pg,
        repository=cast(Any, DirectSearchStub()),
        curation=PostgresCurationStore(pg),
        curation_quality=PostgresCurationQualityStore(pg),
    )

    evaluation = _evaluate_direct_quality(
        ctx,
        task,
        [make_direct_evidence()],
        campaign_hypothesis=None,
    )
    stored = PostgresCurationStore(pg).get_run(run.run_id)

    assert evaluation.run_outcome is CurationRunOutcome.APPLIED
    assert stored is not None
    assert stored.outcome is CurationRunOutcome.APPLIED


def test_action_identity_mismatch_is_unobserved(pg: PostgresConnectionManager) -> None:
    """Reject quality credit when an action claims the wrong direct evidence ID."""
    memory_id = uuid4()
    mutation = CurationQualityMutation(
        mutation_id=uuid4(),
        operation="rewrite_memory",
        affected_memory_ids=(memory_id,),
        applied=True,
        verified=True,
        evidence_id="evidence-1",
        action_identity_required=True,
    )
    repository = EvidenceRepository()
    evidence = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=DirectSearchStub(),
        repository=cast(Any, repository),
        sample_rate=1.0,
    ).evaluate(run=cast(Any, make_run_stub()), mutations=[mutation])

    assert evidence[0].status == QualityOutcome.UNOBSERVED.value
    assert evidence[0].neutral_reason == "action_identity_mismatch"
    assert evidence[0].productive_mutation_count == 0


def test_missing_action_identity_is_unobserved(pg: PostgresConnectionManager) -> None:
    """Reject quality credit when direct evidence has no durable identity."""
    memory_id = uuid4()
    mutation = CurationQualityMutation(
        mutation_id=uuid4(),
        operation="rewrite_memory",
        affected_memory_ids=(memory_id,),
        applied=True,
        verified=True,
        action_identity_required=True,
    )
    repository = EvidenceRepository()
    evidence = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=DirectSearchStub(),
        repository=cast(Any, repository),
        sample_rate=1.0,
    ).evaluate(run=cast(Any, make_run_stub()), mutations=[mutation])

    assert evidence[0].status == QualityOutcome.UNOBSERVED.value
    assert evidence[0].neutral_reason == "action_identity_missing"
    assert evidence[0].productive_mutation_count == 0


def test_missing_trusted_query_is_neutral_without_productive_credit(pg: PostgresConnectionManager) -> None:
    mutation = _mutation()
    repository = EvidenceRepository()
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=DirectSearchStub(),
        repository=cast(Any, repository),
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(run=cast(Any, make_run_stub()), mutations=[mutation])

    assert evidence[0].status == QualityOutcome.UNOBSERVED.value
    assert evidence[0].neutral_reason in {"incomplete_replay", "no_trusted_query"}
    assert evidence[0].productive_mutation_count == 0
    assert repository.values == list(evidence)


def test_unverified_direct_evidence_cannot_escalate(pg: PostgresConnectionManager) -> None:
    mutation = _mutation(outcome="applied_unverified")
    candidate_repository = SimpleNamespace(
        get_candidate_state=lambda _memory_id: None,
        put_candidate_state=lambda _state: pytest.fail("unverified evidence escalated"),
    )
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=DirectSearchStub(),
        repository=cast(Any, EvidenceRepository()),
        candidate_repository=cast(Any, candidate_repository),
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(run=cast(Any, make_run_stub()), mutations=[mutation])

    assert evidence[0].status == QualityOutcome.UNVERIFIED.value
    assert evidence[0].productive_mutation_count == 0
    assert should_escalate_quality(QualityOutcome.UNVERIFIED, mutation_verified=False) is False


def test_synthetic_incomplete_replay_is_unobserved_without_retrieval_credit(pg: PostgresConnectionManager) -> None:
    """Keep synthetic probes from turning incomplete replay into productive quality."""
    memory_id = uuid4()
    mutation = CurationQualityMutation(
        mutation_id=uuid4(),
        operation="rewrite_memory",
        affected_memory_ids=(memory_id,),
        verified=True,
        evidence_id="direct-evidence",
        after_entities={
            str(memory_id): {
                "title": "Synthetic probe target",
                "summary": "A replay-free quality target.",
            }
        },
    )
    repository = EvidenceRepository()
    evidence = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=DirectSearchStub(),
        repository=cast(Any, repository),
        sample_rate=1.0,
    ).evaluate(run=cast(Any, make_run_stub()), mutations=[mutation])

    assert evidence[0].status == QualityOutcome.UNOBSERVED.value
    assert evidence[0].neutral_reason == "incomplete_replay"
    assert evidence[0].retrieval_utility_delta is None
    assert evidence[0].productive_mutation_count == 0


def test_quality_evidence_persists_advisory_writing_diagnostics(pg: PostgresConnectionManager) -> None:
    """Persist bounded writing signals without changing the quality outcome."""
    memory_id = uuid4()
    mutation = CurationQualityMutation(
        mutation_id=uuid4(),
        operation="rewrite_memory",
        affected_memory_ids=(memory_id,),
        verified=True,
        evidence_id="diagnostics-evidence",
        before_entities={
            str(memory_id): {
                "title": "Auth",
                "summary": "Auth note.",
                "content": "See src/auth.py for ENG-741.",
            }
        },
        after_entities={
            str(memory_id): {
                "title": "JWT client authentication",
                "summary": "JWT authentication uses src/auth.py for ENG-742.",
                "content": "See src/auth.py for ENG-742.",
            }
        },
    )
    run = _direct_quality_run(make_direct_task())
    PostgresCurationStore(pg).create_run(run)
    store = PostgresCurationQualityStore(pg)
    evidence = CurationQualitySampler(
        quality_query=store,
        search=DirectSearchStub(),
        repository=store,
        sample_rate=1.0,
    ).evaluate(run=run, mutations=[mutation])

    diagnostics = evidence[0].engagement_evidence["retrieval_diagnostics"]
    assert isinstance(diagnostics, dict)
    assert diagnostics["records_compared"] == 1
    assert diagnostics["before_anchor_count"] == 2
    assert diagnostics["after_anchor_count"] == 2
    assert diagnostics["preserved_anchor_count"] == 1
    assert diagnostics["advisory_reasons"] == ["concrete_anchors_not_preserved"]
    assert evidence[0].status == QualityOutcome.UNOBSERVED.value

    stored = store.list_quality_evidence(run_id=evidence[0].run_id)
    stored_diagnostics = stored[0].engagement_evidence["retrieval_diagnostics"]
    assert stored_diagnostics == diagnostics
