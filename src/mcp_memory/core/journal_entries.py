"""Journal entry values and retention constants shared by System 1 journal backends."""

from __future__ import annotations

ALL_WORKSPACES = object()
RECOVERABLE_RETENTION_SECONDS = 48 * 60 * 60


class JournalEntry:
    """A single System 1 journal entry."""

    __slots__ = ("content", "id", "status", "timestamp", "workspace_id")

    def __init__(self, id: int, content: str, workspace_id: str | None, timestamp: float, status: str) -> None:
        self.id = id
        self.content = content
        self.workspace_id = workspace_id
        self.timestamp = timestamp
        self.status = status

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "content": self.content,
            "workspace_id": self.workspace_id,
            "timestamp": self.timestamp,
            "status": self.status,
        }
