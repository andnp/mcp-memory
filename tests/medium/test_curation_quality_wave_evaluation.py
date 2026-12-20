from __future__ import annotations

import json
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import uuid4

import pytest

from mcp_memory.config import PostgresStorageConfig
from mcp_memory.core.curation_models import CampaignHypothesis, CampaignTargetMode
from mcp_memory.core.curation_quality import CurationQualityEvidence, CurationQualitySampler
from mcp_memory.core.curation_quality_policy import QualityOutcome
from mcp_memory.curation_quality_store import PostgresCurationQualityStore
from mcp_memory.curation_records import CandidateDisposition, CurationCandidateState
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_curation_store import PostgresCurationStore
from tests.support.curation_quality_fixtures import SearchStub, make_context, make_receipt, make_run
from tests.support.postgres_queries import execute_postgres

pytestmark = pytest.mark.medium


@pytest.fixture
def pg(postgres_storage_config: PostgresStorageConfig) -> Generator[PostgresConnectionManager]:
    manager = PostgresConnectionManager(postgres_storage_config)
    try:
        yield manager
    finally:
        manager.close()


def test_quality_sampler_accepts_content_improvement_without_search_query(pg: PostgresConnectionManager) -> None:
    now = datetime.now(UTC)
    run = make_run(created_at=now)
    PostgresCurationStore(pg).create_run(run)
    memory_id = uuid4()
    event_id = uuid4()
    execute_postgres(pg,
        """
        INSERT INTO memory_mutation_events (id, operation, actor_kind, status, created_at)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (str(event_id), "rewrite_memory", "curator", "applied", now.isoformat()),
    )
    execute_postgres(pg,
        """
        INSERT INTO memory_record_revisions (
            event_id, memory_id, role, before_exists, before_snapshot,
            after_exists, after_snapshot
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (
            str(event_id),
            str(memory_id),
            "target",
            True,
            json.dumps(
                {
                    "record": {
                        "title": "Auth",
                        "summary": "Added auth.",
                        "content": "Short note.",
                    }
                }
            ),
            True,
            json.dumps(
                {
                    "record": {
                        "title": "JWT client authentication requires coverage",
                        "summary": "JWT client authentication requires coverage in the API test suite.",
                        "content": "JWT coverage is required in src/auth.py; error ENG-741 confirmed the missing path.",
                    }
                }
            ),
        ),
    )
    receipt = make_receipt(
        run.run_id,
        event_id=event_id,
        applied_at=now,
    ).model_copy(update={"affected_ids": [memory_id]})
    evidence = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=SearchStub([]),
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    ).evaluate(run=run, receipts=[receipt])

    assert evidence[0].status == QualityOutcome.VERIFIED_ONLY.value
    assert evidence[0].content_quality_improved is True
    assert (evidence[0].content_quality_delta or 0.0) > 0
    assert evidence[0].useful_work is True
    assert evidence[0].wave_status == "accepted"
    assert evidence[0].productive_mutation_count == 0


def test_quality_sampler_rejects_content_regression_without_search_query(pg: PostgresConnectionManager) -> None:
    now = datetime.now(UTC)
    run = make_run(created_at=now)
    PostgresCurationStore(pg).create_run(run)
    memory_id = uuid4()
    event_id = uuid4()
    execute_postgres(pg,
        """
        INSERT INTO memory_mutation_events (id, operation, actor_kind, status, created_at)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (str(event_id), "rewrite_memory", "curator", "applied", now.isoformat()),
    )
    execute_postgres(pg,
        """
        INSERT INTO memory_record_revisions (
            event_id, memory_id, role, before_exists, before_snapshot,
            after_exists, after_snapshot
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (
            str(event_id),
            str(memory_id),
            "target",
            True,
            json.dumps(
                {
                    "record": {
                        "title": "JWT client authentication requires coverage",
                        "summary": "JWT client authentication requires coverage in the API test suite.",
                        "content": "JWT coverage is required in src/auth.py; error ENG-741 confirmed the missing path.",
                    }
                }
            ),
            True,
            json.dumps(
                {
                    "record": {
                        "title": "Auth",
                        "summary": "Added auth.",
                        "content": "Short note.",
                    }
                }
            ),
        ),
    )
    receipt = make_receipt(
        run.run_id,
        event_id=event_id,
        applied_at=now,
    ).model_copy(update={"affected_ids": [memory_id]})
    evidence = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=SearchStub([]),
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    ).evaluate(run=run, receipts=[receipt])

    assert evidence[0].content_quality_improved is False
    assert evidence[0].useful_work is False
    assert evidence[0].wave_status == "rejected"
    assert evidence[0].productive_mutation_count == 0


def test_quality_sampler_accepts_coherent_multi_action_wave(pg: PostgresConnectionManager) -> None:
    now = datetime.now(UTC)
    run = make_run(created_at=now)
    PostgresCurationStore(pg).create_run(run)
    memory_ids = [uuid4(), uuid4()]
    goal_id = uuid4()
    for index, memory_id in enumerate(memory_ids, start=1):
        execute_postgres(pg,
            """
            INSERT INTO memories (id, title, content, type, created_at, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (str(memory_id), "title", "content", "fact", now.isoformat(), now.isoformat()),
        )
        execute_postgres(pg,
            """
            INSERT INTO memory_tool_events (
                invocation_id, caller_kind, event_kind, memory_id, query_text,
                result_rank, result_count, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                "wave-query",
                "user",
                "search",
                str(memory_id),
                "wave retrieval",
                index,
                2,
                (now - timedelta(minutes=1)).timestamp(),
            ),
        )
    receipts = [
        make_receipt(
            run.run_id,
            event_id=uuid4(),
            applied_at=now,
        ).model_copy(update={"affected_ids": [memory_id]})
        for memory_id in memory_ids
    ]
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=SearchStub([make_context(str(goal_id)), make_context(str(memory_ids[0]))]),
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(
        run=run,
        receipts=receipts,
        campaign_hypothesis=CampaignHypothesis(
            query="wave retrieval",
            expected_memory_ids=[goal_id],
            target_mode=CampaignTargetMode.TOP_K,
            minimum_improvement=0.1,
        ),
    )

    assert len(evidence) == 2
    assert {item.wave_id for item in evidence} != {None}
    assert {item.wave_status for item in evidence} == {"accepted"}
    assert {item.productive_mutation_count for item in evidence} == {0}
    assert evidence[0].wave_action_ids == evidence[1].wave_action_ids


def test_quality_sampler_accepts_net_positive_heuristic_wave_with_local_loss(pg: PostgresConnectionManager) -> None:
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=SearchStub([]),
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    )
    run = make_run()
    receipts = [make_receipt(run.run_id, event_id=uuid4()), make_receipt(run.run_id, event_id=uuid4())]
    raw = [
        CurationQualityEvidence(
            run_id=run.run_id,
            action_id=receipts[0].action_id,
            operation="rewrite_memory",
            policy_version="1",
            status="evaluated",
            query_id="q1",
            retrieval_utility_delta=1.0,
            useful_work=True,
            retrieval_regression_count=0,
            created_at=datetime.now(UTC),
        ),
        CurationQualityEvidence(
            run_id=run.run_id,
            action_id=receipts[1].action_id,
            operation="rewrite_memory",
            policy_version="1",
            status="evaluated",
            query_id="q2",
            retrieval_utility_delta=-0.2,
            useful_work=False,
            retrieval_regression_count=1,
            created_at=datetime.now(UTC),
        ),
    ]
    sampler._evaluate_action = cast(
        Any,
        lambda run, receipt, campaign_hypothesis: raw[receipts.index(receipt)],
    )

    evidence = sampler._evaluate_wave(run, receipts, None, wave_id=uuid4())

    assert {item.wave_status for item in evidence} == {"accepted"}
    assert {item.productive_mutation_count for item in evidence} == {0}


def test_quality_sampler_rejects_net_negative_wave_despite_local_content_gain(pg: PostgresConnectionManager) -> None:
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=SearchStub([]),
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    )
    run = make_run()
    receipts = [
        make_receipt(run.run_id, event_id=uuid4()),
        make_receipt(run.run_id, event_id=uuid4()),
        make_receipt(run.run_id, event_id=uuid4()),
    ]
    raw = [
        CurationQualityEvidence(
            run_id=run.run_id,
            action_id=receipts[0].action_id,
            operation="rewrite_memory",
            policy_version="1",
            status="evaluated",
            query_id="q1",
            retrieval_utility_delta=-0.3,
            content_quality_delta=-0.25,
            retrieval_regression_count=1,
            created_at=datetime.now(UTC),
        ),
        CurationQualityEvidence(
            run_id=run.run_id,
            action_id=receipts[1].action_id,
            operation="rewrite_memory",
            policy_version="1",
            status="evaluated",
            query_id="q2",
            retrieval_utility_delta=-0.4,
            content_quality_delta=0.375,
            useful_work=True,
            retrieval_regression_count=1,
            created_at=datetime.now(UTC),
        ),
        CurationQualityEvidence(
            run_id=run.run_id,
            action_id=receipts[2].action_id,
            operation="normalize_memory",
            policy_version="1",
            status="content_evaluated",
            content_quality_delta=0.0,
            created_at=datetime.now(UTC),
        ),
    ]
    sampler._evaluate_action = cast(
        Any,
        lambda run, receipt, campaign_hypothesis: raw[receipts.index(receipt)],
    )

    evidence = sampler._evaluate_wave(run, receipts, None, wave_id=uuid4())

    assert {item.wave_status for item in evidence} == {"rejected"}
    assert {item.productive_mutation_count for item in evidence} == {0}


def test_quality_sampler_keeps_explicit_target_loss_strict(pg: PostgresConnectionManager) -> None:
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=SearchStub([]),
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    )
    run = make_run()
    receipt = make_receipt(run.run_id, event_id=uuid4())
    evidence = CurationQualityEvidence(
        run_id=run.run_id,
        action_id=receipt.action_id,
        operation="rewrite_memory",
        policy_version="1",
        status="evaluated",
        query_id="goal",
        retrieval_utility_delta=1.0,
        useful_work=True,
        acceptance_met=False,
        retrieval_regression_count=0,
        created_at=datetime.now(UTC),
    )
    sampler._evaluate_action = cast(Any, lambda run, receipt, campaign_hypothesis: evidence)

    result = sampler._evaluate_wave(
        run,
        [receipt],
        CampaignHypothesis(query="goal", expected_memory_ids=[uuid4()]),
        wave_id=uuid4(),
    )

    assert result[0].wave_status == "rejected"


def test_quality_sampler_rejects_wave_when_one_action_regresses(pg: PostgresConnectionManager) -> None:
    now = datetime.now(UTC)
    run = make_run(created_at=now)
    PostgresCurationStore(pg).create_run(run)
    target, collateral = uuid4(), uuid4()
    for memory_id in (target, collateral):
        execute_postgres(pg,
            """
            INSERT INTO memories (id, title, content, type, created_at, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (str(memory_id), "title", "content", "fact", now.isoformat(), now.isoformat()),
        )
        execute_postgres(pg,
            """
            INSERT INTO memory_tool_events (
                invocation_id, caller_kind, event_kind, memory_id, query_text,
                result_rank, result_count, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                f"query-{memory_id}",
                "user",
                "search",
                str(memory_id),
                "wave regression",
                1,
                1,
                (now - timedelta(minutes=1)).timestamp(),
            ),
        )
    receipts = [
        make_receipt(run.run_id, event_id=uuid4(), applied_at=now).model_copy(
            update={"affected_ids": [memory_id]}
        )
        for memory_id in (target, collateral)
    ]
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=SearchStub([make_context(str(collateral))]),
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(run=run, receipts=receipts)

    assert evidence
    assert {item.wave_status for item in evidence} == {"rejected"}
    assert {item.productive_mutation_count for item in evidence} == {0}


def test_quality_sampler_keeps_neutral_quality_evidence_non_escalating(pg: PostgresConnectionManager) -> None:
    now = datetime.now(UTC)
    run = make_run(created_at=now)
    curation_store = PostgresCurationStore(pg)
    curation_store.create_run(run)
    memory_id = uuid4()
    receipt = make_receipt(run.run_id, event_id=uuid4(), applied_at=now).model_copy(
        update={"affected_ids": [memory_id]}
    )
    initial = CurationCandidateState(
        memory_id=memory_id,
        disposition=CandidateDisposition.ACTIONED,
        last_disposition_reason="verified_receipt",
        escalation_count=2,
    )
    curation_store.put_candidate_state(initial)
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=SearchStub([]),
        repository=PostgresCurationQualityStore(pg),
        candidate_repository=curation_store,
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(
        run=run,
        receipts=[receipt],
        campaign_hypothesis=CampaignHypothesis(query="important", minimum_improvement=0.5),
    )

    assert evidence[0].status == QualityOutcome.UNOBSERVED.value
    assert evidence[0].acceptance_met is None
    assert curation_store.get_candidate_state(memory_id) == initial


def test_quality_sampler_ignores_maintenance_searches(pg: PostgresConnectionManager) -> None:
    now = datetime.now(UTC)
    run = make_run(created_at=now)
    PostgresCurationStore(pg).create_run(run)
    memory_id = uuid4()
    execute_postgres(pg,
        """
        INSERT INTO memories (
            id, title, content, type, status, created_at, updated_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (str(memory_id), "title", "content", "observation", "active", now.isoformat(), now.isoformat()),
    )
    execute_postgres(pg,
        """
        INSERT INTO memory_tool_events (
            invocation_id, caller_kind, event_kind, memory_id, query_text,
            result_rank, result_count, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            "maintenance-query",
            "internal",
            "search",
            str(memory_id),
            "maintenance-only query",
            1,
            1,
            (now - timedelta(minutes=1)).timestamp(),
        ),
    )
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=SearchStub([]),
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(
        run=run,
        receipts=[
            make_receipt(
                run.run_id,
                event_id=uuid4(),
                applied_at=now,
            ).model_copy(update={"affected_ids": [memory_id]}),
        ],
    )

    assert evidence[0].status == QualityOutcome.UNOBSERVED.value


def test_quality_sampler_marks_link_work_structural_only(pg: PostgresConnectionManager) -> None:
    run = make_run()
    PostgresCurationStore(pg).create_run(run)
    search = SearchStub([])
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=search,
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(
        run=run,
        receipts=[
            make_receipt(
                run.run_id,
                event_id=uuid4(),
            ).model_copy(update={"operation": "create_link"})
        ],
    )

    assert evidence[0].status == "structural_only"
    assert evidence[0].useful_work is None
    assert search.calls in (None, [])
