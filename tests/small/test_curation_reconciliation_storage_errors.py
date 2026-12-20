from __future__ import annotations

from collections.abc import Sequence
from typing import cast
from uuid import UUID, uuid4

import psycopg.errors
import pytest

from mcp_memory.core.curation_reconciliation import (
    CurationReconciler,
    CurationReconciliationDisposition,
)
from mcp_memory.core.ports.curation import CurationRepository
from mcp_memory.core.ports.maintenance import MaintenanceReadRepositoryLike
from mcp_memory.curation_records import CurationActionReceipt, CurationRun, CurationRunState


class _FakeCurationStore:
    def __init__(self, *, runs: list[CurationRun], list_runs_error: BaseException | None = None) -> None:
        self._runs = runs
        self._list_runs_error = list_runs_error
        self.receipt_errors: list[BaseException] = []

    def list_runs(self, *, limit: int = 100) -> Sequence[CurationRun]:
        if self._list_runs_error is not None:
            raise self._list_runs_error
        return self._runs

    def list_receipts(self, run_id: UUID, *, limit: int = 100) -> Sequence[CurationActionReceipt]:
        if self.receipt_errors:
            raise self.receipt_errors.pop(0)
        return []


def _run() -> CurationRun:
    return CurationRun(
        run_id=uuid4(),
        frontier_key="frontier",
        context_fingerprint="context",
        state=CurationRunState.EXECUTING,
    )


def _reconciler(store: _FakeCurationStore) -> CurationReconciler:
    return CurationReconciler(
        cast(CurationRepository, store),
        cast(MaintenanceReadRepositoryLike, object()),
        sleep=lambda _seconds: None,
    )


class TestLockContentionDefers:
    def test_lock_on_run_listing_defers_the_whole_pass(self) -> None:
        """Defer reconciliation without blocking when Postgres keeps refusing the run listing."""
        store = _FakeCurationStore(
            runs=[],
            list_runs_error=psycopg.errors.LockNotAvailable("could not obtain lock"),
        )

        outcomes = _reconciler(store).reconcile()

        assert len(outcomes) == 1
        assert outcomes[0].disposition is CurationReconciliationDisposition.DEFER
        assert outcomes[0].reason_code == "storage_locked"

    def test_lock_on_receipt_read_defers_only_that_run(self) -> None:
        """Defer a run whose receipts stay locked, identifying it for retry."""
        run = _run()
        store = _FakeCurationStore(runs=[run])
        store.receipt_errors = [psycopg.errors.LockNotAvailable("could not obtain lock")] * 3

        outcome = _reconciler(store).reconcile_run(run)

        assert outcome is not None
        assert outcome.disposition is CurationReconciliationDisposition.DEFER
        assert outcome.reason_code == "storage_locked"
        assert outcome.run_id == run.run_id

    def test_transient_lock_is_retried_before_reconciling(self) -> None:
        """Retry a briefly contended read so a clearing lock does not defer the run."""
        run = _run()
        store = _FakeCurationStore(runs=[run])
        store.receipt_errors = [psycopg.errors.LockNotAvailable("could not obtain lock")]

        outcomes = _reconciler(store).reconcile()

        assert outcomes == []


class TestStorageFailureBlocks:
    def test_non_lock_receipt_failure_blocks_the_run(self) -> None:
        """Block a run when its receipts cannot be read for a non-contention reason."""
        run = _run()
        store = _FakeCurationStore(runs=[run])
        store.receipt_errors = [psycopg.errors.UndefinedTable("relation does not exist")]

        outcome = _reconciler(store).reconcile_run(run)

        assert outcome is not None
        assert outcome.disposition is CurationReconciliationDisposition.BLOCK
        assert outcome.reason_code == "receipt_read_failed"

    def test_non_lock_run_listing_failure_propagates(self) -> None:
        """Surface a non-contention listing failure instead of masking it as a deferral."""
        store = _FakeCurationStore(
            runs=[],
            list_runs_error=psycopg.errors.UndefinedTable("relation does not exist"),
        )

        with pytest.raises(psycopg.errors.UndefinedTable):
            _reconciler(store).reconcile()
