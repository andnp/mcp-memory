from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from mcp_memory.core.curation_reconciliation import (
    CurationProviderAttribution,
    ProviderAttemptIdentity,
    reconcile_provider_attempts,
)
from mcp_memory.curation_records import CurationRun

pytestmark = pytest.mark.small


def test_provider_attempt_reconciliation_requires_exact_run_identity() -> None:
    """Accept provider attempts only when task and execution epoch agree."""
    task_id = uuid4()
    run = CurationRun(
        run_id=uuid4(),
        task_id=task_id,
        execution_epoch=4,
        frontier_key="direct",
        context_fingerprint="context",
    )

    result = reconcile_provider_attempts(
        run,
        [ProviderAttemptIdentity(str(task_id), 4, "task:4:req:1")],
    )

    assert result.disposition is CurationProviderAttribution.EXACT
    assert result.attempt_identities == ("task:4:req:1",)


def test_provider_attempt_reconciliation_fails_closed_for_missing_and_mismatched_rows() -> None:
    """Keep missing and conflicting provider attribution visible at run level."""
    task_id = uuid4()
    run = CurationRun(
        run_id=uuid4(),
        task_id=task_id,
        execution_epoch=4,
        frontier_key="direct",
        context_fingerprint="context",
    )

    missing = reconcile_provider_attempts(run, [SimpleNamespace(task_id=str(task_id), execution_epoch=4)])
    mismatched = reconcile_provider_attempts(
        run,
        [ProviderAttemptIdentity(str(uuid4()), 4, "other:4:req:1")],
    )

    assert missing.disposition is CurationProviderAttribution.MISSING
    assert mismatched.disposition is CurationProviderAttribution.MISMATCHED
