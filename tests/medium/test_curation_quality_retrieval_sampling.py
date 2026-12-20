from __future__ import annotations

import json
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from typing import cast
from uuid import uuid4

import pytest

from mcp_memory.config import PostgresStorageConfig
from mcp_memory.core.curation_models import CampaignHypothesis, CampaignTargetMode
from mcp_memory.core.curation_quality import CurationQualitySampler
from mcp_memory.core.curation_quality_policy import QualityOutcome
from mcp_memory.curation_quality_store import PostgresCurationQualityStore
from mcp_memory.curation_records import CurationActionReceipt, CurationReceiptState
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_curation_store import PostgresCurationStore
from tests.support.curation_quality_fixtures import SearchStub, make_context, make_receipt, make_run
from tests.support.postgres_queries import execute_postgres, executemany_postgres, query_postgres

pytestmark = pytest.mark.medium


@pytest.fixture
def pg(postgres_storage_config: PostgresStorageConfig) -> Generator[PostgresConnectionManager]:
    manager = PostgresConnectionManager(postgres_storage_config)
    try:
        yield manager
    finally:
        manager.close()


def test_quality_sampler_persists_no_query_without_positive_quality(pg: PostgresConnectionManager) -> None:
    run = make_run()
    PostgresCurationStore(pg).create_run(run)
    receipt = make_receipt(run.run_id, event_id=uuid4(), applied_at=datetime.now(UTC))
    search = SearchStub([])
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=search,
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(run=run, receipts=[receipt])

    assert evidence[0].status == QualityOutcome.UNOBSERVED.value
    assert evidence[0].useful_work is None
    assert search.calls in (None, [])


def test_quality_sampler_uses_bounded_read_backed_engagement(pg: PostgresConnectionManager) -> None:
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=SearchStub([]),
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    )
    target_id, co_result_id = uuid4(), uuid4()
    executemany_postgres(pg,
        """
        INSERT INTO memories (id, title, content, type, created_at, updated_at)
        VALUES (%s, %s, %s, %s, %s, %s)
        """,
        [
            (str(target_id), "target", "target", "fact", "2026-01-01", "2026-01-01"),
            (str(co_result_id), "co-result", "co-result", "fact", "2026-01-01", "2026-01-01"),
        ],
    )
    rows = [
        ("episode-1", "external", "search", str(target_id), 100.0),
        ("episode-1", "external", "search", str(co_result_id), 100.0),
        ("episode-1-read", "external", "read", str(co_result_id), 120.0),
        ("episode-2", "external", "search", str(target_id), 200.0),
        ("internal", "internal", "search", str(target_id), 210.0),
        ("future", "external", "read", str(target_id), 400.0),
    ]
    executemany_postgres(pg,
        """
        INSERT INTO memory_tool_events (
            invocation_id, caller_kind, event_kind, memory_id, created_at
        ) VALUES (%s, %s, %s, %s, %s)
        """,
        rows,
    )
    engagement = sampler._read_backed_engagement(
        [target_id],
        cutoff=datetime.fromtimestamp(300.0, UTC),
    )

    evidence = cast(dict[str, object], engagement["evidence"])
    assert evidence["positive"] == 0
    assert evidence["conditional_negative"] == 1
    assert evidence["weak_negative"] == 1
    assert evidence["unknown"] == 0
    assert engagement["utility_delta"] == pytest.approx(-0.07)


def test_quality_sampler_replays_before_after_without_instrumenting_reads(pg: PostgresConnectionManager) -> None:
    now = datetime.now(UTC)
    run = make_run(created_at=now)
    PostgresCurationStore(pg).create_run(run)
    event_id = uuid4()
    memory_id = uuid4()
    receipt = CurationActionReceipt(
        run_id=run.run_id,
        action_id=uuid4(),
        operation="rewrite_memory",
        affected_ids=[memory_id],
        status=CurationReceiptState.VERIFIED,
        mutation_event_id=event_id,
        intent_hash="intent",
        applied_at=now,
    )
    noise_ids = [uuid4() for _ in range(6)]
    for value in (memory_id, *noise_ids):
        execute_postgres(pg,
            """
            INSERT INTO memories (
                id, title, content, type, status, created_at, updated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (str(value), "title", "content", "observation", "active", now.isoformat(), now.isoformat()),
        )
    execute_postgres(pg,
        """
        INSERT INTO memory_mutation_events (
            id, operation, actor_kind, curation_run_id, status, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s)
        """,
        (str(event_id), "rewrite_memory", "maintenance", str(run.run_id), "applied", now.isoformat()),
    )
    executemany_postgres(pg,
        """
        INSERT INTO memory_tool_events (
            invocation_id, caller_kind, event_kind, memory_id, query_text, result_rank,
            result_count, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        [
            (
                "query-1",
                "external",
                "search",
                str(noise_id),
                "important",
                index + 1,
                7,
                (now - timedelta(minutes=1)).timestamp(),
            )
            for index, noise_id in enumerate(noise_ids)
        ]
        + [
            (
                "query-1",
                "external",
                "search",
                str(memory_id),
                "important",
                7,
                7,
                (now - timedelta(minutes=1)).timestamp(),
            )
        ],
    )
    executemany_postgres(pg,
        """
        INSERT INTO memory_tool_events (
            invocation_id, caller_kind, event_kind, memory_id, query_text, result_rank,
            result_count, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        [
            (
                f"noise-{index}",
                "maintenance",
                "search",
                str(noise_ids[0]),
                "unrelated",
                1,
                1,
                now.timestamp(),
            )
            for index in range(1001)
        ],
    )
    execute_postgres(pg,
        """
        INSERT INTO memory_record_revisions (
            event_id, memory_id, role, before_exists, before_snapshot,
            after_exists, after_snapshot
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (str(event_id), str(memory_id), "target", True, json.dumps({"content": "before"}), True, "{}"),
    )
    search = SearchStub([make_context(str(memory_id), content="after")])
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=search,
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    )
    before_event_count = query_postgres(pg, "SELECT COUNT(*) FROM memory_tool_events")[0][0]

    evidence = sampler.evaluate(
        run=run,
        receipts=[receipt],
        campaign_hypothesis=CampaignHypothesis(
            query="important",
            expected_memory_ids=[memory_id],
            minimum_improvement=0.5,
        ),
    )

    assert evidence[0].status == "evaluated"
    assert evidence[0].query_id == "query-1"
    assert evidence[0].before_ranked_memory_ids == [*noise_ids, memory_id]
    assert evidence[0].after_ranked_memory_ids == [memory_id]
    assert evidence[0].useful_work is True
    assert evidence[0].acceptance_met is True
    assert (evidence[0].retrieval_utility_delta or 0.0) >= 0.5
    assert evidence[0].payload_size_change is None
    assert search.calls == ["important"]
    assert query_postgres(pg, "SELECT COUNT(*) FROM memory_tool_events")[0][0] == before_event_count


def test_quality_sampler_recovers_explicit_zero_result_goal(pg: PostgresConnectionManager) -> None:
    now = datetime.now(UTC)
    run = make_run(created_at=now)
    PostgresCurationStore(pg).create_run(run)
    memory_id = uuid4()
    receipt = make_receipt(run.run_id, event_id=uuid4(), applied_at=now).model_copy(
        update={"affected_ids": [memory_id]}
    )
    execute_postgres(pg,
        """
        INSERT INTO memory_tool_events (
            invocation_id, caller_kind, event_kind, memory_id, query_text,
            result_rank, result_count, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            "zero-result-goal",
            "external",
            "search",
            None,
            "find the goal",
            None,
            0,
            (now - timedelta(minutes=1)).timestamp(),
        ),
    )
    search = SearchStub([make_context(str(memory_id))])
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=search,
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(
        run=run,
        receipts=[receipt],
        campaign_hypothesis=CampaignHypothesis(
            query="find the goal",
            expected_memory_ids=[memory_id],
            target_mode=CampaignTargetMode.ZERO_RESULTS,
            minimum_improvement=1.0,
        ),
    )

    assert evidence[0].status == "evaluated"
    assert evidence[0].query_id == "zero-result-goal"
    assert evidence[0].zero_result_change == -1
    assert evidence[0].acceptance_met is True
    assert search.calls == ["find the goal"]


def test_quality_sampler_excludes_unrelated_explicit_zero_result_searches(pg: PostgresConnectionManager) -> None:
    now = datetime.now(UTC)
    run = make_run(created_at=now)
    PostgresCurationStore(pg).create_run(run)
    memory_id = uuid4()
    receipt = make_receipt(run.run_id, event_id=uuid4(), applied_at=now).model_copy(
        update={"affected_ids": [memory_id]}
    )
    execute_postgres(pg,
        """
        INSERT INTO memory_tool_events (
            invocation_id, caller_kind, event_kind, memory_id, query_text,
            result_rank, result_count, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            "unrelated-zero-result",
            "external",
            "search",
            None,
            "unrelated goal",
            None,
            0,
            (now - timedelta(minutes=1)).timestamp(),
        ),
    )
    search = SearchStub([make_context(str(memory_id))])
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=search,
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(
        run=run,
        receipts=[receipt],
        campaign_hypothesis=CampaignHypothesis(
            query="find the goal",
            expected_memory_ids=[memory_id],
            target_mode=CampaignTargetMode.ZERO_RESULTS,
            minimum_improvement=1.0,
        ),
    )

    assert evidence[0].status == QualityOutcome.UNOBSERVED.value
    assert evidence[0].neutral_reason == "no_trusted_query"
    assert search.calls in (None, [])


@pytest.mark.parametrize("mode", [CampaignTargetMode.RANK, CampaignTargetMode.TOP_K])
def test_quality_sampler_resolves_absent_explicit_goal_from_exact_query(
    pg: PostgresConnectionManager,
    mode: CampaignTargetMode,
) -> None:
    now = datetime.now(UTC)
    run = make_run(created_at=now)
    PostgresCurationStore(pg).create_run(run)
    event_id = uuid4()
    memory_id = uuid4()
    noise_id = uuid4()
    receipt = make_receipt(run.run_id, event_id=event_id, applied_at=now).model_copy(
        update={"affected_ids": [memory_id]}
    )
    executemany_postgres(pg,
        """
        INSERT INTO memories (
            id, title, content, type, status, created_at, updated_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        [
            (
                str(value),
                "title",
                "content",
                "observation",
                "active",
                now.isoformat(),
                now.isoformat(),
            )
            for value in (memory_id, noise_id)
        ],
    )
    executemany_postgres(pg,
        """
        INSERT INTO memory_tool_events (
            invocation_id, caller_kind, event_kind, memory_id, query_text,
            result_rank, result_count, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        [
            (
                "goal-query",
                "external",
                "search",
                str(noise_id),
                "find target",
                1,
                1,
                (now - timedelta(minutes=1)).timestamp(),
            ),
            (
                "unrelated-query",
                "external",
                "search",
                str(memory_id),
                "other query",
                1,
                1,
                (now - timedelta(minutes=1)).timestamp(),
            ),
        ],
    )
    search = SearchStub([make_context(str(memory_id))])
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=search,
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(
        run=run,
        receipts=[receipt],
        campaign_hypothesis=CampaignHypothesis(
            query="find target",
            expected_memory_ids=[memory_id],
            target_mode=mode,
            top_k=1,
            minimum_improvement=1.0,
        ),
    )

    assert evidence[0].status == "evaluated"
    assert evidence[0].query_id == "goal-query"
    assert evidence[0].before_ranked_memory_ids == [noise_id]
    assert evidence[0].after_ranked_memory_ids == [memory_id]
    assert evidence[0].useful_work is True
    assert evidence[0].acceptance_met is True
    assert search.calls == ["find target"]


def test_quality_sampler_escalates_retrieval_regression(pg: PostgresConnectionManager) -> None:
    now = datetime.now(UTC)
    run = make_run(created_at=now)
    curation_store = PostgresCurationStore(pg)
    curation_store.create_run(run)
    event_id = uuid4()
    memory_id = uuid4()
    receipt = CurationActionReceipt(
        run_id=run.run_id,
        action_id=uuid4(),
        operation="rewrite_memory",
        affected_ids=[memory_id],
        status=CurationReceiptState.VERIFIED,
        mutation_event_id=event_id,
        intent_hash="intent",
        applied_at=now,
    )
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
        INSERT INTO memory_mutation_events (
            id, operation, actor_kind, curation_run_id, status, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s)
        """,
        (str(event_id), "rewrite_memory", "maintenance", str(run.run_id), "applied", now.isoformat()),
    )
    execute_postgres(pg,
        """
        INSERT INTO memory_tool_events (
            invocation_id, caller_kind, event_kind, memory_id, query_text, result_rank,
            result_count, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            "query-regression",
            "external",
            "search",
            str(memory_id),
            "important",
            1,
            1,
            (now - timedelta(minutes=1)).timestamp(),
        ),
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
            json.dumps({"content": "before"}),
            True,
            json.dumps({"record": {"status": "active"}}),
        ),
    )
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=SearchStub([]),
        repository=PostgresCurationQualityStore(pg),
        candidate_repository=curation_store,
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(run=run, receipts=[receipt])

    assert evidence[0].retrieval_regression_count == 1
    candidate = curation_store.get_candidate_state(memory_id)
    assert candidate is not None
    assert candidate.disposition.value == "escalated"
    assert candidate.last_disposition_reason == "retrieval_regression"


def test_quality_sampler_escalates_explicit_acceptance_failure(pg: PostgresConnectionManager) -> None:
    now = datetime.now(UTC)
    run = make_run(created_at=now)
    curation_store = PostgresCurationStore(pg)
    curation_store.create_run(run)
    memory_id = uuid4()
    receipt = make_receipt(run.run_id, event_id=uuid4(), applied_at=now).model_copy(
        update={"affected_ids": [memory_id]}
    )
    execute_postgres(pg,
        """
        INSERT INTO memories (
            id, title, content, type, status, created_at, updated_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (
            str(memory_id),
            "Acceptance target",
            "Durable acceptance target.",
            "observation",
            "active",
            now.isoformat(),
            now.isoformat(),
        ),
    )
    execute_postgres(pg,
        """
        INSERT INTO memory_tool_events (
            invocation_id, caller_kind, event_kind, memory_id, query_text,
            result_rank, result_count, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            "acceptance-query",
            "external",
            "search",
            str(memory_id),
            "important",
            1,
            1,
            (now - timedelta(minutes=1)).timestamp(),
        ),
    )
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=SearchStub([make_context(str(memory_id))]),
        repository=PostgresCurationQualityStore(pg),
        candidate_repository=curation_store,
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(
        run=run,
        receipts=[receipt],
        campaign_hypothesis=CampaignHypothesis(
            query="important",
            expected_memory_ids=[memory_id],
            minimum_improvement=0.5,
        ),
    )

    assert evidence[0].status == "evaluated"
    assert evidence[0].acceptance_met is False
    assert evidence[0].retrieval_regression_count == 0
    candidate = curation_store.get_candidate_state(memory_id)
    assert candidate is not None
    assert candidate.disposition.value == "escalated"
    assert candidate.last_disposition_reason == "acceptance_not_met"
    assert candidate.coverage_evidence_json["quality_regression"]["acceptance_met"] is False
    assert candidate.coverage_evidence_json["quality_regression"]["neutral_reason"] is None


def test_quality_sampler_excludes_archived_merge_sources(pg: PostgresConnectionManager) -> None:
    now = datetime.now(UTC)
    run = make_run(created_at=now)
    PostgresCurationStore(pg).create_run(run)
    event_id = uuid4()
    active_id = uuid4()
    archived_id = uuid4()
    executemany_postgres(pg,
        """
        INSERT INTO memories (
            id, title, content, type, status, created_at, updated_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        [
            (
                str(memory_id),
                "title",
                "content",
                "observation",
                "active",
                now.isoformat(),
                now.isoformat(),
            )
            for memory_id in (active_id, archived_id)
        ],
    )
    execute_postgres(pg,
        """
        INSERT INTO memory_mutation_events (
            id, operation, actor_kind, curation_run_id, status, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s)
        """,
        (str(event_id), "merge_memories", "maintenance", str(run.run_id), "applied", now.isoformat()),
    )
    executemany_postgres(pg,
        """
        INSERT INTO memory_record_revisions (
            event_id, memory_id, role, before_exists, before_snapshot,
            after_exists, after_snapshot
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        [
            (
                str(event_id),
                str(active_id),
                "target",
                True,
                "{}",
                True,
                json.dumps({"record": {"status": "active"}}),
            ),
            (
                str(event_id),
                str(archived_id),
                "target",
                True,
                "{}",
                True,
                json.dumps({"record": {"status": "archived"}}),
            ),
        ],
    )
    receipt = CurationActionReceipt(
        run_id=run.run_id,
        action_id=uuid4(),
        operation="merge_memories",
        affected_ids=[active_id, archived_id],
        status=CurationReceiptState.VERIFIED,
        mutation_event_id=event_id,
        intent_hash="intent",
        applied_at=now,
    )
    sampler = CurationQualitySampler(
        quality_query=PostgresCurationQualityStore(pg),
        search=SearchStub([]),
        repository=PostgresCurationQualityStore(pg),
        sample_rate=1.0,
    )

    assert sampler._intended_memory_ids(receipt) == [active_id]


def test_quality_sampler_skips_non_applied_receipts(pg: PostgresConnectionManager) -> None:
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
        receipts=[make_receipt(run.run_id, status=CurationReceiptState.REJECTED)],
    )

    assert evidence == ()
    assert search.calls in (None, [])
