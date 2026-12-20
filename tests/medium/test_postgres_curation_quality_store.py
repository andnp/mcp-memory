from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from mcp_memory.core.curation_quality import CurationQualityEvidence
from mcp_memory.curation_quality_store import PostgresCurationQualityStore
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_curation_store import PostgresCurationStore
from tests.support.curation_quality_fixtures import make_run

pytestmark = pytest.mark.medium


def test_postgres_quality_store_commits_evidence(postgres_manager: PostgresConnectionManager) -> None:
    run = make_run()
    PostgresCurationStore(postgres_manager).create_run(run)
    store = PostgresCurationQualityStore(postgres_manager)
    evidence = CurationQualityEvidence(
        run_id=run.run_id,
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
