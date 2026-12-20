from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from mcp_memory.config import PostgresStorageConfig
from mcp_memory.core.curation_quality import CurationQualityEvidence
from mcp_memory.curation_quality_store import PostgresCurationQualityStore
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_curation_store import PostgresCurationStore
from tests.support.curation_quality_fixtures import make_run

pytestmark = pytest.mark.medium


@pytest.fixture
def pg(postgres_storage_config: PostgresStorageConfig) -> Generator[PostgresConnectionManager]:
    manager = PostgresConnectionManager(postgres_storage_config)
    try:
        yield manager
    finally:
        manager.close()


def test_postgres_quality_store_persists_acceptance_evidence(pg: PostgresConnectionManager) -> None:
    run = make_run()
    PostgresCurationStore(pg).create_run(run)
    evidence = CurationQualityEvidence(
        run_id=run.run_id,
        action_id=uuid4(),
        operation="rewrite_memory",
        affected_memory_ids=[uuid4()],
        policy_version="policy",
        status="evaluated",
        retrieval_utility_delta=0.5,
        acceptance_met=False,
        neutral_reason=None,
        created_at=datetime.now(UTC),
    )
    store = PostgresCurationQualityStore(pg)

    store.put_quality_evidence(evidence)
    store.put_quality_evidence(evidence)

    stored = store.list_quality_evidence()
    assert len(stored) == 1
    assert stored[0].retrieval_utility_delta == 0.5
    assert stored[0].acceptance_met is False
    assert stored[0].neutral_reason is None
