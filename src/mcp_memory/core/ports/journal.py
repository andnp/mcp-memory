from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from mcp_memory.core.journal_entries import ALL_WORKSPACES, JournalEntry


@dataclass(frozen=True)
class RepeatedClaimSummary:
    count: int
    highest_claim_count: int


class RecordThoughtWritebackEntry(Protocol):
    @property
    def outbox_id(self) -> int: ...

    @property
    def content(self) -> str: ...

    @property
    def workspace_id(self) -> str | None: ...

    @property
    def timestamp(self) -> float: ...


class RecordThoughtWritebackPort(Protocol):
    def enqueue_record_thought_outbox_entry(
        self,
        *,
        content: str,
        workspace_id: str | None,
        timestamp: float,
        max_entries: int,
    ) -> RecordThoughtWritebackEntry | None: ...

    def list_record_thought_outbox_entries(
        self,
        *,
        limit: int,
    ) -> Sequence[RecordThoughtWritebackEntry]: ...

    def delete_record_thought_outbox_entries(self, outbox_ids: list[int]) -> None: ...

    def count_record_thought_outbox_entries(self) -> int: ...


class System1JournalPort(Protocol):
    def record(self, content: str, workspace_id: str | None = None) -> JournalEntry: ...

    def get_pending(
        self, limit: int = 50, workspace_id: str | None | object = ALL_WORKSPACES
    ) -> list[JournalEntry]: ...

    def claim_pending(
        self,
        *,
        task_id: str,
        limit: int = 50,
        workspace_id: str | None | object = ALL_WORKSPACES,
        claimed_at: float | None = None,
    ) -> list[JournalEntry]: ...

    def release_claims(self, task_id: str) -> list[int]: ...

    def move_claims_to_recoverable(self, task_id: str, *, recoverable_until: float | None = None) -> list[int]: ...

    def get_claimed_entry_ids(self, task_id: str) -> list[int]: ...

    def release_claimed_entry_ids(self, task_id: str, entry_ids: list[int]) -> list[int]: ...

    def move_claimed_entry_ids_to_recoverable(
        self, task_id: str, entry_ids: list[int], *, recoverable_until: float | None = None
    ) -> list[int]: ...

    def purge_expired_recoverable(self, *, now: float | None = None) -> list[int]: ...

    def count_by_status(self, workspace_id: str | None | object = ALL_WORKSPACES) -> dict[str, int]: ...

    def get_oldest_pending_timestamp(self, workspace_id: str | None | object = ALL_WORKSPACES) -> float | None: ...

    def get_latest_thought_timestamp(self, workspace_id: str | None | object = ALL_WORKSPACES) -> float | None: ...

    def summarize_repeated_claims(self, *, min_claim_count: int) -> RepeatedClaimSummary: ...
