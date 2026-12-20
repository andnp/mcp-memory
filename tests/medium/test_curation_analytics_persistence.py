from __future__ import annotations

import json
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from mcp_memory.config import PostgresStorageConfig
from mcp_memory.core.curation_quality import CurationQualityEvidence
from mcp_memory.curation_quality_store import PostgresCurationQualityStore
from mcp_memory.curation_records import CurationRun, CurationRunOutcome, CurationRunState
from mcp_memory.management.analytics_curation import build_curation_metrics
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_curation_store import PostgresCurationStore
from tests.support.postgres_queries import execute_postgres

pytestmark = pytest.mark.medium


@pytest.fixture
def pg(postgres_storage_config: PostgresStorageConfig) -> Generator[PostgresConnectionManager]:
    manager = PostgresConnectionManager(postgres_storage_config)
    try:
        yield manager
    finally:
        manager.close()


def test_curation_metrics_use_persisted_receipts_and_history_not_provider_claims(pg: PostgresConnectionManager) -> None:
    now = datetime(2026, 7, 15, 12, 0, tzinfo=UTC)
    created_at = now - timedelta(hours=1)
    run_id = str(uuid4())
    action_id = str(uuid4())
    event_id = str(uuid4())
    memory_id = str(uuid4())
    execute_postgres(
        pg,
        """
        INSERT INTO curation_runs (
            run_id, frontier_key, context_fingerprint, state, outcome,
            rejection_codes_json, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (
            run_id,
            "frontier",
            "fingerprint",
            "terminal",
            "no_op",
            json.dumps(["unsafe_operation"]),
            created_at.isoformat(),
        ),
    )
    execute_postgres(
        pg,
        """
        INSERT INTO curation_action_receipts (
            run_id, action_id, operation, status, intent_hash, error_code
        ) VALUES (%s, %s, %s, %s, %s, %s)
        """,
        (run_id, action_id, "normalize_memory", "verified", "intent-hash", None),
    )
    execute_postgres(
        pg,
        """
        INSERT INTO memory_mutation_events (
            id, operation, actor_kind, family, curation_run_id, provider_id,
            status, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            event_id,
            "normalize_memory",
            "maintenance",
            "curator",
            run_id,
            "provider-claim-only",
            "applied",
            created_at.isoformat(),
        ),
    )
    execute_postgres(
        pg,
        """
        INSERT INTO memory_record_revisions (
            event_id, memory_id, role, before_exists, after_exists,
            before_snapshot, after_snapshot
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (event_id, memory_id, "target", True, True, "{}", "{}"),
    )
    execute_postgres(
        pg,
        """
        INSERT INTO curation_candidate_state (
            memory_id, disposition, consecutive_no_op_count, cooldown_until
        ) VALUES (%s, %s, %s, %s)
        """,
        (memory_id, "cooldown", 2, (now + timedelta(hours=2)).isoformat()),
    )

    metrics = build_curation_metrics(pg, window_hours=24, now=now.timestamp())

    assert metrics.run_states == {"terminal": 1}
    assert metrics.operation_counts == {"normalize_memory": 1}
    assert metrics.rejection_reasons == {"unsafe_operation": 1}
    assert metrics.no_op_runs == 1
    assert metrics.candidate.no_op_candidates == 1
    assert metrics.candidate.cooldown_candidates == 1
    assert metrics.provider_disclosure.by_provider == {"provider-claim-only": 1}
    assert metrics.history.restorable_event_count == 1
    assert metrics.history.restore_available is True
    assert metrics.verified_yield == 1.0
    assert metrics.verified_receipt_count == 1
    assert metrics.retrieval_quality.verified_receipt_count == 1
    assert metrics.retrieval_quality.productive_quality_count == 0
    assert metrics.retrieval_quality.outcome_counts["unobserved"] == 1
    assert metrics.retrieval_quality.unobserved_reason_counts == {
        "missing_quality_evidence": 1,
    }


def test_curation_metrics_ignore_provider_reported_mutation_counts(pg: PostgresConnectionManager) -> None:
    now = datetime(2026, 7, 15, 12, 0, tzinfo=UTC)
    execute_postgres(
        pg,
        """
        INSERT INTO task_runs (id, task_id, task_name, status, started_at, completed_at, duration_seconds, result_json)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            str(uuid4()),
            str(uuid4()),
            "memory-curator",
            "completed",
            now.timestamp(),
            now.timestamp(),
            0.0,
            json.dumps({"mutations": 99}),
        ),
    )

    metrics = build_curation_metrics(pg, window_hours=24, now=now.timestamp())

    assert metrics.operation_counts == {}
    assert metrics.verified_receipt_count == 0
    assert metrics.verified_yield == 0.0


def test_curation_quality_metrics_separate_neutral_results_and_denominators(pg: PostgresConnectionManager) -> None:
    now = datetime(2026, 7, 15, 12, 0, tzinfo=UTC)
    run_id = uuid4()
    execute_postgres(
        pg,
        """
        INSERT INTO curation_runs (
            run_id, frontier_key, context_fingerprint, state, outcome, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s)
        """,
        (str(run_id), "frontier", "fingerprint", "terminal", "applied", now.isoformat()),
    )
    quality_store = PostgresCurationQualityStore(pg)
    for status, operation, useful_work, delta in (
        ("evaluated", "normalize_memory", True, 0.3),
        ("evaluated", "rewrite_memory", False, -0.2),
        ("no_query", "normalize_memory", False, 0.0),
        ("no_query", "normalize_memory", None, None),
        ("structural_only", "create_link", None, None),
    ):
        quality_store.put_quality_evidence(
            CurationQualityEvidence(
                run_id=run_id,
                action_id=uuid4(),
                operation=operation,
                policy_version="test",
                status=status,
                useful_work=useful_work,
                content_quality_delta=delta,
                content_quality_improved=None if delta is None else delta > 0,
                created_at=now,
            )
        )

    quality = build_curation_metrics(pg, window_hours=24, now=now.timestamp()).retrieval_quality

    assert quality.evaluated_action_count == 2
    assert quality.quality_observed_action_count == 2
    assert quality.useful_work_count == 1
    assert quality.useful_work_observed_action_count == 2
    assert quality.useful_work_rate == pytest.approx(1 / 2, abs=0.0001)
    assert quality.content_evaluated_action_count == 2
    assert quality.content_quality_improved_count == 1
    assert quality.content_quality_neutral_count == 0
    assert quality.content_quality_regression_count == 1
    assert quality.content_quality_delta == pytest.approx(0.1)


def test_curation_quality_metrics_report_outcomes_and_unobserved_reasons(pg: PostgresConnectionManager) -> None:
    now = datetime(2026, 7, 15, 12, 0, tzinfo=UTC)
    run_id = uuid4()
    execute_postgres(
        pg,
        """
        INSERT INTO curation_runs (run_id, frontier_key, context_fingerprint, state, outcome, created_at)
        VALUES (%s, %s, %s, %s, %s, %s)
        """,
        (str(run_id), "frontier", "fingerprint", "terminal", "applied", now.isoformat()),
    )
    quality_store = PostgresCurationQualityStore(pg)
    for status, reason, delta in (
        ("productive", None, 0.2),
        ("structural_only", "structural_delta_observed", None),
        ("neutral", "content_quality_flat", None),
        ("regressed", None, -0.2),
        ("unverified", "mutation_evidence_unverified", None),
        ("no_query", "no_trusted_query", None),
        ("neutral_no_trusted_query", "no_trusted_query", None),
    ):
        quality_store.put_quality_evidence(
            CurationQualityEvidence(
                run_id=run_id,
                action_id=uuid4(),
                operation="normalize_memory",
                policy_version="test",
                status=status,
                neutral_reason=reason,
                content_quality_delta=delta,
                created_at=now,
            )
        )

    quality = build_curation_metrics(pg, window_hours=24, now=now.timestamp()).retrieval_quality

    assert quality.outcome_counts == {
        "neutral": 1,
        "productive": 1,
        "regressed": 1,
        "structural_only": 1,
        "unobserved": 2,
        "unverified": 1,
        "verified_only": 0,
    }
    assert quality.productive_quality_count == 2
    assert quality.unobserved_reason_counts == {
        "no_trusted_query": 2,
    }


def test_curation_quality_metrics_are_empty_without_persisted_data(pg: PostgresConnectionManager) -> None:
    quality = build_curation_metrics(
        pg,
        window_hours=24,
        now=datetime(2026, 7, 15, 12, 0, tzinfo=UTC).timestamp(),
    ).retrieval_quality

    assert quality.verified_receipt_count == 0
    assert quality.productive_quality_count == 0
    assert quality.outcome_counts == {
        "neutral": 0,
        "productive": 0,
        "regressed": 0,
        "structural_only": 0,
        "unobserved": 0,
        "unverified": 0,
        "verified_only": 0,
    }
    assert quality.unobserved_reason_counts == {}


def test_curation_metrics_report_plan_yield_failures_retries_and_categories(pg: PostgresConnectionManager) -> None:
    now = datetime(2026, 7, 15, 12, 0, tzinfo=UTC)
    runs = [
        ("no-op", "no_op", None, {"planner_attempts": 1}),
        ("invalid", "invalid_plan", None, {"planner_attempts": 2}),
        ("provider", "provider_failed", None, {"planner_attempts": 1}),
        ("applied", "applied", None, {"planner_attempts": 2}),
        ("verification", "verification_failed", "retry", {"planner_attempts": 1}),
    ]
    for suffix, outcome, retry_reason, budget_usage in runs:
        execute_postgres(
            pg,
            """
            INSERT INTO curation_runs (
                run_id, frontier_key, context_fingerprint, state, outcome,
                retry_reason, budget_usage_json, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                suffix,
                "frontier",
                "fingerprint",
                "terminal",
                outcome,
                retry_reason,
                json.dumps(budget_usage),
                now.isoformat(),
            ),
        )
    for run_id, operation, status in (
        ("applied", "normalize_memory", "verified"),
        ("applied", "create_link", "verified"),
        ("verification", "rewrite_memory", "verification_failed"),
    ):
        execute_postgres(
            pg,
            """
            INSERT INTO curation_action_receipts (
                run_id, action_id, operation, status, intent_hash
            ) VALUES (%s, %s, %s, %s, %s)
            """,
            (run_id, str(uuid4()), operation, status, f"intent-{run_id}-{operation}"),
        )

    metrics = build_curation_metrics(pg, window_hours=24, now=now.timestamp())

    assert metrics.valid_plan_count == 3
    assert metrics.valid_plan_rate == 0.6
    assert metrics.no_op_rate == 0.2
    assert metrics.verification_failure_count == 1
    assert metrics.provider_failure_count == 1
    assert metrics.retry_count == 3
    assert metrics.mutation_categories == {
        "content_tag": 2,
        "structural_link": 1,
    }


def test_quality_metrics_project_sampled_evidence(pg: PostgresConnectionManager) -> None:
    now = datetime.now(UTC)
    run = CurationRun(
        run_id=uuid4(),
        frontier_key="frontier",
        context_fingerprint="context",
        state=CurationRunState.TERMINAL,
        outcome=CurationRunOutcome.APPLIED,
        created_at=now,
    )
    PostgresCurationStore(pg).create_run(run)
    affected_ids = [uuid4()]
    quality_store = PostgresCurationQualityStore(pg)
    quality_store.put_quality_evidence(
        CurationQualityEvidence(
            run_id=run.run_id,
            action_id=uuid4(),
            operation="rewrite_memory",
            affected_memory_ids=affected_ids,
            policy_version=run.policy_version,
            status="no_query",
            created_at=now,
        )
    )
    quality_store.put_quality_evidence(
        CurationQualityEvidence(
            run_id=run.run_id,
            action_id=uuid4(),
            operation="create_link",
            affected_memory_ids=affected_ids,
            policy_version=run.policy_version,
            status="structural_only",
            created_at=now,
        )
    )

    metrics = build_curation_metrics(pg, window_hours=24, now=now.timestamp())

    assert metrics.verified_yield == 0.0
    assert metrics.retrieval_quality.sampled_action_count == 2
    assert metrics.retrieval_quality.no_query_action_count == 1
    assert metrics.retrieval_quality.structural_only_action_count == 1
