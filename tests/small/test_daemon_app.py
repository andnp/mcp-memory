from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

import mcp_memory.core.journal_operations as journal_operations_module
import mcp_memory.daemon_app as daemon_app_module
import mcp_memory.daemon_background as daemon_background
from mcp_memory.core.ports.journal import System1JournalPort
from mcp_memory.daemon_ports import WritebackDependencies
from mcp_memory.storage.shared_read_cache import SharedReadCache

pytestmark = pytest.mark.small


def test_flush_record_thought_writeback_once_noops_without_writeback_capability() -> None:
    """The flush does nothing when composition found no writeback port."""

    daemon = SimpleNamespace(writeback=None)
    flush_calls: list[str] = []

    def _unexpected_flush(*args, **kwargs):
        del args, kwargs
        flush_calls.append("called")
        raise AssertionError("writeback helper should not run when cache mode is inactive")

    assert daemon_background.flush_record_thought_writeback_once(cast(Any, daemon), flush_fn=_unexpected_flush) == 0
    assert flush_calls == []


@pytest.mark.asyncio
async def test_warm_embedding_model_uses_daemon_embedder_port() -> None:
    """Warmup invokes the typed embedder capability and reports its result."""

    class _Embedder:
        def cache_model(self) -> bool:
            return True

    daemon = SimpleNamespace(resources=SimpleNamespace(embedder=_Embedder()))

    assert await daemon_app_module._warm_embedding_model(daemon) is True
    assert await daemon_app_module._warm_embedding_model(
        SimpleNamespace(resources=SimpleNamespace(embedder=None))
    ) is False


@pytest.mark.asyncio
async def test_failed_search_preparation_is_logged_without_stopping_the_daemon(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Preparing search at startup is optional work: when it fails, the daemon keeps running
    and the failure is logged as an error, which raises a health alert.
    """

    class _BrokenSearch:
        def prepare_search(self) -> None:
            raise RuntimeError("model missing")

    daemon = SimpleNamespace(memory=SimpleNamespace(relational_search=_BrokenSearch()))

    await daemon_background.prepare_search(cast(Any, daemon))

    assert [record.levelname for record in caplog.records] == ["ERROR"]


@pytest.mark.asyncio
async def test_backup_loop_skips_recent_postgres_startup_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A recent dump prevents an idle-shutdown restart from dumping again.

    The test exercises the Postgres suffix selection through the loop.
    """
    from mcp_memory.config import Config

    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    (backup_dir / "memory-pg-recent.dump").write_text("dump", encoding="utf-8")

    config = Config()
    config.backups.interval_seconds = 3600.0
    config.backups.create_startup_snapshot = True
    config.storage.postgres.dsn = "postgresql://user:password@db.example.test/mcp_memory"
    daemon = SimpleNamespace(
        memory=SimpleNamespace(config=config, memory_path=tmp_path / "memories"),
        resources=SimpleNamespace(storage=SimpleNamespace(db_manager=object())),
    )
    backup_calls: list[str] = []

    def _unexpected_backup(*args, **kwargs):
        del args, kwargs
        backup_calls.append("called")
        raise AssertionError("recent startup snapshots should be skipped")

    async def _stop_after_check(_interval_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(daemon_background, "resolve_backup_dir", lambda: backup_dir)
    monkeypatch.setattr(daemon_background.asyncio, "sleep", _stop_after_check)
    monkeypatch.setattr(daemon_background, "create_and_prune_postgres_backup", _unexpected_backup)

    with pytest.raises(KeyboardInterrupt):
        await daemon_background.run_periodic_backup_loop(cast(Any, daemon))

    assert backup_calls == []


@pytest.mark.asyncio
async def test_record_thought_writeback_flush_loop_runs_immediately_then_polls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flush loop runs once immediately, then observes its poll interval."""

    call_times: list[float] = []
    first_call = threading.Event()
    second_call = threading.Event()

    def _fake_flush_once(_daemon) -> int:
        call_times.append(time.monotonic())
        if len(call_times) == 1:
            first_call.set()
        elif len(call_times) == 2:
            second_call.set()
        return 0

    monkeypatch.setattr(daemon_background, "flush_record_thought_writeback_once", _fake_flush_once)

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="daemon-app-test")
    started_at = time.monotonic()
    task = asyncio.create_task(
        daemon_background.run_record_thought_writeback_flush_loop(
            cast(Any, SimpleNamespace()),
            executor=executor,
            poll_seconds=0.5,
        )
    )

    try:
        assert await asyncio.to_thread(first_call.wait, 0.2)
        assert second_call.is_set() is False
        assert call_times[0] - started_at < 0.2

        assert await asyncio.to_thread(second_call.wait, 1.0)
        assert call_times[1] - call_times[0] >= 0.35
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.to_thread(executor.shutdown, True)


@pytest.mark.asyncio
async def test_record_thought_writeback_flush_loop_shutdown_does_not_wait_for_timed_out_authoritative_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation leaves an in-flight authoritative write for executor shutdown."""

    cache = SharedReadCache(tmp_path / "shared_read_cache.sqlite3")
    assert cache.enqueue_record_thought_outbox_entry(
        content="queued thought",
        workspace_id="workspace-a",
        timestamp=10.0,
        max_entries=4,
    ) is not None

    started = threading.Event()
    release = threading.Event()
    completed = threading.Event()

    class SlowJournal:
        def record_with_timestamp(
            self,
            content: str,
            workspace_id: str | None = None,
            *,
            timestamp: float | None = None,
        ):
            started.set()
            try:
                assert release.wait(timeout=1.0)
            finally:
                completed.set()

    daemon = SimpleNamespace(
        writeback=WritebackDependencies(
            journal=cast(System1JournalPort, SlowJournal()),
            task_queue=None,
            writeback_cache=cache,
        ),
    )
    monkeypatch.setattr(
        journal_operations_module,
        "_RECORD_THOUGHT_AUTHORITATIVE_TIMEOUT_SECONDS",
        0.01,
    )

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="daemon-app-shutdown-test")
    task = asyncio.create_task(
        daemon_background.run_record_thought_writeback_flush_loop(
            cast(Any, daemon),
            executor=executor,
            poll_seconds=60.0,
        )
    )

    try:
        assert await asyncio.to_thread(started.wait, 0.5)
        await asyncio.sleep(0.05)

        assert cache.count_record_thought_outbox_entries() == 1
        assert completed.is_set() is False

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        shutdown_started = time.monotonic()
        await asyncio.to_thread(executor.shutdown, True)
        assert (time.monotonic() - shutdown_started) < 0.2
        assert completed.is_set() is False
        assert cache.count_record_thought_outbox_entries() == 1
    finally:
        release.set()
        assert await asyncio.to_thread(completed.wait, 1.0)
