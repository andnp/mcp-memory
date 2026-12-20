from __future__ import annotations

import psycopg
import psycopg.errors

TRANSIENT_STORAGE_ERRORS: tuple[type[BaseException], ...] = (psycopg.OperationalError,)


def is_lock_contention(exc: BaseException) -> bool:
    return isinstance(
        exc,
        (
            psycopg.errors.LockNotAvailable,
            psycopg.errors.DeadlockDetected,
            psycopg.errors.SerializationFailure,
        ),
    )
