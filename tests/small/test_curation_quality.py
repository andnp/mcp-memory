from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, Self, cast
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
from mcp_memory.curation_quality_store import (
    PostgresCurationQualityStore,
)
from mcp_memory.curation_records import (
    CurationCandidateState,
)
from tests.support.curation_quality_fixtures import SearchStub, make_run

pytestmark = pytest.mark.small


class _PostgresQualityCursor:
    def __init__(self, connection: _PostgresQualityConnection) -> None:
        self._cursor = connection.database.cursor()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self._cursor.close()
        return False

    def execute(self, query: str, params: tuple[object, ...] = ()) -> None:
        self._cursor.execute(query.replace("%s::jsonb", "?").replace("%s", "?"), params)

    def fetchall(self) -> list[tuple[object, ...]]:
        return self._cursor.fetchall()


class _PostgresQualityConnection:
    def __init__(self) -> None:
        self.database = sqlite3.connect(":memory:")
        self.database.execute(
            """
            CREATE TABLE curation_quality_evidence (
                run_id TEXT NOT NULL,
                action_id TEXT NOT NULL,
                operation TEXT NOT NULL,
                affected_memory_ids_json TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                query_id TEXT,
                status TEXT NOT NULL,
                before_ranked_ids_json TEXT NOT NULL,
                after_ranked_ids_json TEXT NOT NULL,
                retrieval_regression_count INTEGER,
                zero_result_change INTEGER,
                payload_size_change INTEGER,
                useful_work INTEGER,
                created_at TEXT NOT NULL,
                retrieval_utility_delta REAL,
                acceptance_met INTEGER,
                neutral_reason TEXT,
                content_quality_score_before REAL,
                content_quality_score_after REAL,
                content_quality_delta REAL,
                content_quality_improved INTEGER,
                engagement_utility_delta REAL,
                engagement_evidence_json TEXT NOT NULL DEFAULT '{}',
                evidence_id TEXT,
                PRIMARY KEY (run_id, action_id)
            )
            """
        )
        self.committed = False

    def cursor(self) -> _PostgresQualityCursor:
        return _PostgresQualityCursor(self)

    def commit(self) -> None:
        self.database.commit()
        self.committed = True

    def rollback(self) -> None:
        self.database.rollback()
        self.committed = False


class _PostgresQualityLease:
    def __init__(self, connection: _PostgresQualityConnection) -> None:
        self.connection = connection
        self.connection.committed = False

    def __enter__(self) -> _PostgresQualityConnection:
        return self.connection

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        if not self.connection.committed:
            self.connection.rollback()
        return False


class _PostgresQualitySession:
    def __init__(self) -> None:
        self.connection = _PostgresQualityConnection()

    def open_connection(self) -> _PostgresQualityLease:
        return _PostgresQualityLease(self.connection)


def test_postgres_quality_store_commits_evidence() -> None:
    session = _PostgresQualitySession()
    store = PostgresCurationQualityStore(cast(Any, session))
    evidence = CurationQualityEvidence(
        run_id=uuid4(),
        action_id=uuid4(),
        operation="create_link",
        affected_memory_ids=[uuid4()],
        policy_version="policy",
        status="no_query",
        retrieval_utility_delta=0.75,
        acceptance_met=True,
        neutral_reason="trusted_query",
        created_at=datetime.now(UTC),
    )

    store.put_quality_evidence(evidence)
    store.put_quality_evidence(evidence)

    stored = store.list_quality_evidence()
    assert len(stored) == 1
    assert stored[0].action_id == evidence.action_id
    assert stored[0].retrieval_utility_delta == 0.75
    assert stored[0].acceptance_met is True
    assert stored[0].neutral_reason == "trusted_query"


def test_quality_hydration_defaults_missing_acceptance_columns() -> None:
    from mcp_memory.curation_quality_store import _from_postgres_row, _from_row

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

    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.execute(
        """
        CREATE TABLE curation_quality_evidence (
            run_id TEXT, action_id TEXT, operation TEXT,
            affected_memory_ids_json TEXT, policy_version TEXT, query_id TEXT,
            status TEXT, before_ranked_ids_json TEXT, after_ranked_ids_json TEXT,
            retrieval_regression_count INTEGER, zero_result_change INTEGER,
            payload_size_change INTEGER, useful_work INTEGER, created_at TEXT
        )
        """
    )
    connection.execute(
        "INSERT INTO curation_quality_evidence VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            str(run_id),
            str(action_id),
            "rewrite_memory",
            "[]",
            "policy",
            None,
            "no_query",
            "[]",
            "[]",
            None,
            None,
            None,
            None,
            row[13],
        ),
    )

    sqlite_evidence = _from_row(
        connection.execute("SELECT * FROM curation_quality_evidence").fetchone()
    )

    assert sqlite_evidence.run_id == run_id
    assert sqlite_evidence.retrieval_utility_delta is None
    assert sqlite_evidence.acceptance_met is None
    assert sqlite_evidence.neutral_reason is None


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


