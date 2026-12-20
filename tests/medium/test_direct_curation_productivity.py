from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest

from mcp_memory.config import PostgresStorageConfig
from mcp_memory.core.curation_quality import CurationQualitySampler
from mcp_memory.core.curation_quality_inputs import CurationQualityMutation
from mcp_memory.core.curation_quality_policy import QualityOutcome
from mcp_memory.curation_quality_store import PostgresCurationQualityStore
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from tests.support.direct_quality_fixtures import DirectSearchStub, EvidenceRepository, make_run_stub
from tests.support.postgres_queries import execute_postgres, executemany_postgres

pytestmark = pytest.mark.medium


@pytest.fixture
def pg(postgres_storage_config: PostgresStorageConfig) -> Generator[PostgresConnectionManager]:
    manager = PostgresConnectionManager(postgres_storage_config)
    try:
        yield manager
    finally:
        manager.close()


def test_trusted_direct_query_can_be_productive(pg: PostgresConnectionManager) -> None:
    now = datetime.now(UTC)
    memory_id = uuid4()
    other_id = uuid4()
    executemany_postgres(
        pg,
        """
        INSERT INTO memories (id, title, content, type, created_at, updated_at)
        VALUES (%s, %s, %s, %s, %s, %s)
        """,
        [
            (str(memory_id), "target", "target", "fact", now.isoformat(), now.isoformat()),
            (str(other_id), "other", "other", "fact", now.isoformat(), now.isoformat()),
        ],
    )
    execute_postgres(
        pg,
        """
        INSERT INTO memory_tool_events (
            invocation_id, caller_kind, event_kind, memory_id, query_text,
            result_rank, result_count, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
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
    execute_postgres(
        pg,
        """
        INSERT INTO memory_tool_events (
            invocation_id, caller_kind, event_kind, memory_id, query_text,
            result_rank, result_count, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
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
        quality_query=PostgresCurationQualityStore(pg),
        search=DirectSearchStub([SimpleNamespace(record=SimpleNamespace(id=memory_id))]),
        repository=cast(Any, repository),
        sample_rate=1.0,
    )

    evidence = sampler.evaluate(run=cast(Any, make_run_stub()), mutations=[mutation])

    assert evidence[0].status == QualityOutcome.PRODUCTIVE.value
    assert evidence[0].engagement_evidence["query_provenance"] == "real_user_search"
    assert evidence[0].retrieval_utility_delta is not None
