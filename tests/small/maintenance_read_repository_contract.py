from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def assert_maintenance_read_preserves_telemetry(
    repository: object,
    memory_ids: Sequence[str],
    operation: Callable[[], T],
    *,
    telemetry_snapshot: Callable[[Sequence[str]], object],
) -> T:
    """Run a maintenance read and assert backend telemetry is unchanged."""
    before = telemetry_snapshot(memory_ids)
    result = operation()
    after = telemetry_snapshot(memory_ids)
    assert after == before
    return result
