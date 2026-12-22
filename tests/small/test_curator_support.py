from __future__ import annotations

from types import SimpleNamespace

import pytest

from mcp_memory.core.task_handlers.curator_handlers import _unmutated_curator_records
from mcp_memory.core.task_handlers.curator_support import curator_summary_claims_mutating_actions

pytestmark = pytest.mark.small


def test_curator_summary_detects_actions_before_declined_follow_up() -> None:
    summary = (
        "Rewrote and retagged two records. Reviewed adjacent clusters; "
        "declined merges because the records were distinct."
    )

    assert curator_summary_claims_mutating_actions(summary)


def test_curator_summary_ignores_declined_only_cleanup() -> None:
    summary = "No mutations were made; merges and rewrites were considered but declined."

    assert not curator_summary_claims_mutating_actions(summary)


def test_curator_summary_detects_link_cleanup_actions() -> None:
    assert curator_summary_claims_mutating_actions("Removed two misleading links and added one related link.")


def test_unmutated_records_exclude_only_successful_mutation_targets() -> None:
    """Verify cooldown scope: only memories a successful mutation named are exempt.

    Failed mutations and read calls must not exempt a sampled memory from cooldown.
    """

    ledger = [
        {"kind": "mutation", "status": "success", "memory_ids": ["mutated"]},
        {"kind": "mutation", "status": "error", "memory_ids": ["failed"]},
        {"kind": "read", "status": "success", "memory_ids": ["read-only"]},
    ]
    records = [SimpleNamespace(id=memory_id) for memory_id in ("mutated", "failed", "read-only", "untouched")]

    assert [record.id for record in _unmutated_curator_records(records, ledger)] == [
        "failed",
        "read-only",
        "untouched",
    ]
