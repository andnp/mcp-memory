from __future__ import annotations

import pytest

from mcp_memory.curation_records import CurationReceiptHydrationError
from mcp_memory.storage.postgres_migrations import POSTGRES_MIGRATIONS, POSTGRES_SCHEMA_VERSION

pytestmark = pytest.mark.small


def test_postgres_migration_adds_curation_ledger_as_additive_version() -> None:
    assert POSTGRES_SCHEMA_VERSION == 41
    migration = next(migration for migration in POSTGRES_MIGRATIONS if migration.version == 12)
    assert migration.version == 12
    assert migration.name == "add_curation_ledger"
    assert any("CREATE TABLE IF NOT EXISTS curation_runs" in statement for statement in migration.statements)
    assert any("PRIMARY KEY (run_id, action_id)" in statement for statement in migration.statements)


def test_postgres_migration_adds_ingress_evidence_tables() -> None:
    """The ingress evidence migration preserves identities and lookup paths."""
    migration = next(migration for migration in POSTGRES_MIGRATIONS if migration.version == 33)

    assert migration.name == "add_ingress_evidence"
    statements = " ".join(migration.statements)
    assert "CREATE TABLE IF NOT EXISTS ingress_batch_evidence" in statements
    assert "CREATE TABLE IF NOT EXISTS ingress_action_receipts" in statements
    assert "CREATE TABLE IF NOT EXISTS ingress_source_coverage" in statements
    assert "batch_id TEXT PRIMARY KEY" in statements
    assert "action_id TEXT PRIMARY KEY" in statements
    assert "entry_id TEXT PRIMARY KEY" in statements
    assert "idx_ingress_batch_evidence_execution" in statements
    assert "idx_ingress_action_receipts_batch" in statements


def test_postgres_migration_adds_ingress_quality_evidence() -> None:
    """The quality evidence table is additive and action-identity keyed."""
    migration = next(migration for migration in POSTGRES_MIGRATIONS if migration.version == 34)

    assert migration.name == "add_ingress_quality_evidence"
    statements = " ".join(migration.statements)
    assert "action_id TEXT PRIMARY KEY" in statements
    assert "disposition TEXT NOT NULL" in statements
    assert "query_provenance_json JSONB" in statements


def test_postgres_migration_adds_quality_acceptance_evidence() -> None:
    migration = next(migration for migration in POSTGRES_MIGRATIONS if migration.version == 22)

    assert migration.name == "add_curation_quality_acceptance_evidence"
    statements = " ".join(migration.statements)
    assert "ADD COLUMN IF NOT EXISTS retrieval_utility_delta DOUBLE PRECISION" in statements
    assert "ADD COLUMN IF NOT EXISTS acceptance_met INTEGER" in statements
    assert "ADD COLUMN IF NOT EXISTS neutral_reason TEXT" in statements

    content_migration = next(migration for migration in POSTGRES_MIGRATIONS if migration.version == 23)
    assert content_migration.name == "add_curation_content_quality_evidence"
    content_statements = " ".join(content_migration.statements)
    assert "ADD COLUMN IF NOT EXISTS content_quality_delta DOUBLE PRECISION" in content_statements


def test_postgres_migration_adds_memory_references() -> None:
    migration = next(migration for migration in POSTGRES_MIGRATIONS if migration.version == 18)

    assert migration.name == "add_memory_references"
    assert any("ADD COLUMN IF NOT EXISTS memory_ref BIGINT" in statement for statement in migration.statements)
    assert any("CREATE SEQUENCE IF NOT EXISTS memory_ref_seq" in statement for statement in migration.statements)
    assert any("CREATE UNIQUE INDEX IF NOT EXISTS uq_memories_memory_ref" in statement for statement in migration.statements)


def test_postgres_migration_adds_persistent_search_epochs() -> None:
    migration = next(migration for migration in POSTGRES_MIGRATIONS if migration.version == 19)
    assert migration.name == "add_search_mutation_epochs"
    statements = " ".join(migration.statements)
    assert "search_epoch_keyword" in statements
    assert "search_epoch_vector" in statements
    assert "search_epoch_graph" in statements
    assert "CREATE TRIGGER embeddings_search_epoch" in statements


def test_postgres_json_hydration_accepts_native_jsonb_values() -> None:
    from uuid import uuid4

    from mcp_memory.curation_records import CurationReceiptState
    from mcp_memory.storage.postgres_curation_store import _json_value, _receipt_from_row

    run_id, action_id, memory_id = uuid4(), uuid4(), uuid4()
    descriptor = {
        "schema_version": 1,
        "operation": "archive_memory",
        "target_ids": [str(memory_id)],
        "target_status": "archived",
    }
    receipt = _receipt_from_row(
        (
            run_id,
            action_id,
            "archive_memory",
            [str(memory_id)],
            CurationReceiptState.APPLIED_UNVERIFIED,
            None,
            None,
            None,
            "intent",
            descriptor,
            None,
            None,
            None,
        )
    )
    assert receipt.verification_descriptor is not None
    assert receipt.verification_descriptor.operation == "archive_memory"
    assert _json_value({"key": ["value"]}, default={}) == {"key": ["value"]}


def test_postgres_descriptor_hydration_wraps_malformed_values() -> None:
    from uuid import uuid4

    from mcp_memory.curation_records import CurationReceiptState
    from mcp_memory.storage.postgres_curation_store import _receipt_from_row

    with pytest.raises(CurationReceiptHydrationError, match="descriptor_hydration_failed"):
        _receipt_from_row(
            (
                uuid4(),
                uuid4(),
                "archive_memory",
                [str(uuid4())],
                CurationReceiptState.APPLIED_UNVERIFIED,
                None,
                None,
                None,
                "intent",
                {"operation": "archive_memory", "target_ids": ["not-a-uuid"]},
                None,
                None,
                None,
            )
        )


def test_postgres_receipt_identity_includes_intent_hash_with_legacy_null_wildcard() -> None:
    from uuid import uuid4

    from mcp_memory.curation_records import CurationActionReceipt, CurationReceiptState
    from mcp_memory.storage.postgres_curation_store import _receipt_identity_matches

    common = {
        "run_id": uuid4(),
        "action_id": uuid4(),
        "operation": "archive_memory",
        "affected_ids": [uuid4()],
        "status": CurationReceiptState.APPLIED_UNVERIFIED,
    }
    left = CurationActionReceipt(**common, intent_hash="left")
    right = left.model_copy(update={"intent_hash": "right"})
    assert not _receipt_identity_matches(left, right)
    assert _receipt_identity_matches(left, right.model_copy(update={"intent_hash": None}))
