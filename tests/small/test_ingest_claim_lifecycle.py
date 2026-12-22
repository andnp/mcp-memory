from types import SimpleNamespace
from typing import cast

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.ingest_claim_lifecycle import _finalize_claimed_ingest_entries

pytestmark = pytest.mark.small


class _Journal:
    def __init__(self, claimed_ids: list[int]) -> None:
        self.claimed_ids = claimed_ids
        self.moved_ids: list[int] = []
        self.released_ids: list[int] = []

    def get_claimed_entry_ids(self, task_id: str) -> list[int]:
        return self.claimed_ids

    def move_claimed_entry_ids_to_recoverable(self, task_id: str, entry_ids: list[int]) -> list[int]:
        self.moved_ids = list(entry_ids)
        return list(entry_ids)

    def release_claimed_entry_ids(self, task_id: str, entry_ids: list[int]) -> list[int]:
        self.released_ids = list(entry_ids)
        return list(entry_ids)


def _context(journal: _Journal) -> ApplicationContext:
    return cast(ApplicationContext, SimpleNamespace(journal=journal))


def test_finalize_preserves_legacy_claim_finalization() -> None:
    """Claims without atomic evidence use the legacy move and release flow."""
    journal = _Journal([1, 2])

    result = _finalize_claimed_ingest_entries(_context(journal), task_id="task-1", handled_entry_ids=[1])

    assert result == ([1, 2], [1], [2])


def test_finalize_releases_unhandled_claims() -> None:
    """Unhandled claims return to pending while handled claims become recoverable."""
    journal = _Journal([1, 2])

    result = _finalize_claimed_ingest_entries(_context(journal), task_id="task-1", handled_entry_ids=[])

    assert result == ([1, 2], [], [1, 2])
