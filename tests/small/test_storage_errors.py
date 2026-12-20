from __future__ import annotations

import psycopg.errors
import pytest

from mcp_memory.utils.storage_errors import TRANSIENT_STORAGE_ERRORS, is_lock_contention


class TestLockContention:
    @pytest.mark.parametrize(
        "exc",
        [
            psycopg.errors.LockNotAvailable("could not obtain lock"),
            psycopg.errors.DeadlockDetected("deadlock detected"),
            psycopg.errors.SerializationFailure("could not serialize access"),
        ],
    )
    def test_contention_errors_are_classified_as_lock_contention(self, exc: psycopg.Error) -> None:
        """Treat lock, deadlock, and serialization conflicts as retryable contention."""
        assert is_lock_contention(exc) is True

    @pytest.mark.parametrize(
        "exc",
        [
            psycopg.errors.UniqueViolation("duplicate key"),
            psycopg.errors.UndefinedTable("relation does not exist"),
            psycopg.OperationalError("server closed the connection unexpectedly"),
            ValueError("not a database error"),
        ],
    )
    def test_non_contention_errors_are_not_lock_contention(self, exc: BaseException) -> None:
        """Keep constraint, schema, and connection failures out of the contention path."""
        assert is_lock_contention(exc) is False


class TestTransientStorageErrors:
    def test_connection_loss_is_transient(self) -> None:
        """Classify a dropped Postgres connection as transient."""
        exc = psycopg.OperationalError("server closed the connection unexpectedly")

        assert isinstance(exc, TRANSIENT_STORAGE_ERRORS)

    def test_lock_contention_is_also_transient(self) -> None:
        """Include lock contention in the transient class since it is an OperationalError."""
        exc = psycopg.errors.LockNotAvailable("could not obtain lock")

        assert isinstance(exc, TRANSIENT_STORAGE_ERRORS)

    def test_constraint_violation_is_not_transient(self) -> None:
        """Leave permanent data errors to their callers instead of retrying them."""
        exc = psycopg.errors.UniqueViolation("duplicate key")

        assert not isinstance(exc, TRANSIENT_STORAGE_ERRORS)
