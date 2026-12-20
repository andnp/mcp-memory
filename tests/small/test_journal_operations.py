from __future__ import annotations

import sqlite3
from pathlib import Path
from threading import Event, Thread
from typing import cast

import pytest

from mcp_memory.core import journal_operations as journal_operations_module
from mcp_memory.core.journal import System1Journal
from mcp_memory.core.journal_operations import RecordThoughtOperation
from mcp_memory.storage.shared_read_cache import SharedReadCache

pytestmark = pytest.mark.small


def test_database_manager_close_releases_connection_owned_by_other_thread(db_manager) -> None:
    connection_ready = Event()
    allow_exit = Event()
    errors: list[Exception] = []

    def _worker() -> None:
        connection = db_manager.get_connection()
        connection_ready.set()
        assert allow_exit.wait(timeout=1.0)
        try:
            connection.execute("SELECT 1")
        except sqlite3.ProgrammingError as exc:
            errors.append(exc)

    thread = Thread(target=_worker)
    thread.start()
    assert connection_ready.wait(timeout=1.0)
    db_manager.close()
    allow_exit.set()
    thread.join(timeout=1.0)

    assert not thread.is_alive()
    assert len(errors) == 1


def test_record_thought_falls_back_to_writeback_outbox_on_journal_unavailable(
    tmp_path: Path,
) -> None:
    class UnreachableJournal:
        def record_with_timestamp(self, content, workspace_id=None, timestamp=None):
            raise RuntimeError("journal_unavailable")

    cache = SharedReadCache(tmp_path / "shared_read_cache.sqlite3")
    operation = RecordThoughtOperation(
        cast(System1Journal, UnreachableJournal()),
        task_queue=None,
        workspace_id="workspace-a",
        writeback_cache=cache,
        max_outbox_entries=10,
    )

    payload = operation.execute("a thought recorded during an outage")

    assert payload["entry"]["status"] == "queued_writeback"
    assert payload["degraded"] is True
    assert payload["cache_status"] == "writeback_queued"
    assert cache.count_record_thought_outbox_entries() == 1


def test_record_thought_does_not_flush_writeback_outbox_on_request_path(
    db_manager,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal = System1Journal(db_manager)
    cache = SharedReadCache(tmp_path / "shared_read_cache.sqlite3")
    assert cache.enqueue_record_thought_outbox_entry(
        content="older queued thought",
        workspace_id="workspace-a",
        timestamp=1.0,
        max_entries=10,
    ) is not None

    def _unexpected_flush(*args, **kwargs):
        raise AssertionError("writeback flushing belongs to the daemon loop")

    monkeypatch.setattr(journal_operations_module, "flush_record_thought_writeback_outbox", _unexpected_flush)

    payload = RecordThoughtOperation(
        journal,
        task_queue=None,
        workspace_id="workspace-a",
        writeback_cache=cache,
        max_outbox_entries=10,
    ).execute("new thought")

    assert payload["status"] == "recorded"
    assert "flushed_writeback_entries" not in payload
    assert cache.count_record_thought_outbox_entries() == 1
    assert [entry.content for entry in journal.get_pending(limit=10)] == ["new thought"]


def test_flush_record_thought_writeback_outbox_does_not_duplicate_late_sqlite_completion(
    db_manager,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = SharedReadCache(tmp_path / "shared_read_cache.sqlite3")
    unblock_record = Event()
    completed = Event()
    cleanup_completed = Event()

    class SlowDelegatingJournal(System1Journal):
        def __init__(self) -> None:
            super().__init__(db_manager)

        def record_with_timestamp(
            self,
            content: str,
            workspace_id: str | None = None,
            *,
            timestamp: float | None = None,
        ):
            try:
                assert unblock_record.wait(timeout=1.0)
                return super().record_with_timestamp(content, workspace_id=workspace_id, timestamp=timestamp)
            finally:
                completed.set()

        def close_thread_connection(self) -> None:
            super().close_thread_connection()
            cleanup_completed.set()

    journal = SlowDelegatingJournal()

    monkeypatch.setattr(
        journal_operations_module,
        "_RECORD_THOUGHT_AUTHORITATIVE_TIMEOUT_SECONDS",
        0.01,
    )

    response = journal_operations_module.RecordThoughtOperation(
        SlowDelegatingJournal(),
        task_queue=None,
        workspace_id="workspace-a",
        suppression_config=None,
        writeback_cache=cache,
        max_outbox_entries=4,
    ).execute("slow thought")

    assert response["degraded"] is True
    assert response["cache_status"] == "writeback_queued"
    assert cache.count_record_thought_outbox_entries() == 1

    unblock_record.set()
    assert completed.wait(timeout=1.0)
    assert cleanup_completed.wait(timeout=1.0)
    assert [entry.content for entry in journal.get_pending(limit=10, workspace_id="workspace-a")] == ["slow thought"]

    flush_result = journal_operations_module.flush_record_thought_writeback_outbox(
        journal,
        task_queue=None,
        suppression_config=None,
        writeback_cache=cache,
    )

    pending_entries = journal.get_pending(limit=10, workspace_id="workspace-a")
    assert flush_result.flushed_count == 1
    assert flush_result.flushed_workspace_ids == ("workspace-a",)
    assert cache.count_record_thought_outbox_entries() == 0
    assert [entry.content for entry in pending_entries] == ["slow thought"]
