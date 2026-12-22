from __future__ import annotations

import json
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from mcp_memory.config import PostgresStorageConfig
from mcp_memory.management.analytics_curation import build_curation_metrics
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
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
