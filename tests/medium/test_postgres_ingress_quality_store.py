from __future__ import annotations

from dataclasses import replace

import pytest

from mcp_memory.core.curation_quality_policy import QualityOutcome
from mcp_memory.core.ingress_evidence import IngressQualityEvidence
from mcp_memory.core.ports.ingress import IngressQualityEvidenceConflictError
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_ingress_quality_store import PostgresIngressQualityEvidenceStore

pytestmark = pytest.mark.medium


def _evidence() -> IngressQualityEvidence:
    return IngressQualityEvidence(
        action_id="action-1",
        disposition=QualityOutcome.UNOBSERVED,
        reason="query was not trusted",
        evaluated_at="2026-08-08T12:00:04+00:00",
        evaluator="quality-check-1",
        query_provenance={"query": "memory", "search_epoch": 12},
    )


def test_postgres_quality_store_round_trips_and_replays_immutable_evidence(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """The Postgres repository contract survives native JSONB-like hydration."""
    store = PostgresIngressQualityEvidenceStore(postgres_manager)
    evidence = _evidence()

    assert store.save(evidence) == evidence
    assert store.save(evidence) == evidence
    assert store.get(evidence.action_id) == evidence


def test_postgres_quality_store_rejects_action_identity_conflicts(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """A second disposition for an action fails without overwriting the first."""
    store = PostgresIngressQualityEvidenceStore(postgres_manager)
    evidence = _evidence()
    store.save(evidence)

    with pytest.raises(IngressQualityEvidenceConflictError):
        store.save(replace(evidence, evaluator="different-evaluator"))

    assert store.get(evidence.action_id) == evidence
