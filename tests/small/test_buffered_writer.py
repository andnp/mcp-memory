from __future__ import annotations

import threading

import pytest

from mcp_memory.storage.buffered_writer import BufferedWriter

pytestmark = pytest.mark.small


def test_buffered_writer_flushes_pending_items_on_close() -> None:
    written: list[list[int]] = []
    writer = BufferedWriter[int](
        lambda batch: written.append(list(batch)),
        name="test-close",
        low_watermark=10,
        high_watermark=10,
        flush_interval_seconds=60.0,
    )

    writer.write(1)
    writer.write(2)
    writer.close()

    assert written == [[1, 2]]


def test_buffered_writer_flushes_when_requested() -> None:
    written: list[list[int]] = []
    writer = BufferedWriter[int](
        lambda batch: written.append(list(batch)),
        name="test-flush",
        low_watermark=10,
        high_watermark=10,
        flush_interval_seconds=60.0,
    )

    try:
        writer.write_many([1, 2, 3])
        writer.flush()
    finally:
        writer.close()

    assert written == [[1, 2, 3]]


def test_buffered_writer_auto_flushes_at_low_watermark() -> None:
    written: list[list[int]] = []
    flushed = threading.Event()

    def write_batch(batch: list[int]) -> None:
        written.append(list(batch))
        flushed.set()

    writer = BufferedWriter[int](
        write_batch,
        name="test-watermark",
        low_watermark=1,
        high_watermark=10,
        flush_interval_seconds=0.01,
    )

    try:
        writer.write(7)
        assert flushed.wait(timeout=1.0) is True
    finally:
        writer.close()

    assert written == [[7]]


def test_buffered_writer_keeps_writing_after_a_failed_batch() -> None:
    """
    One failed batch is reported to the caller that flushes it, and later items are
    still written. A database blip must not silence a writer until the next restart.
    """
    written: list[list[int]] = []

    def write_batch(batch: list[int]) -> None:
        if 1 in batch:
            raise ConnectionError("database unavailable")
        written.append(list(batch))

    writer = BufferedWriter[int](write_batch, name="test-recovery", low_watermark=10, flush_interval_seconds=60.0)

    try:
        writer.write(1)
        with pytest.raises(RuntimeError, match="test-recovery failed"):
            writer.flush()

        writer.write(2)
        writer.flush()
    finally:
        writer.close()

    assert written == [[2]]


def test_buffered_writer_reports_an_outage_once(caplog: pytest.LogCaptureFixture) -> None:
    """
    An outage logs its start and its end, not every failed batch. The runtime log uses
    this writer too, so logging each failure would keep generating new failing batches.
    """
    available = False

    def write_batch(_batch: list[int]) -> None:
        if not available:
            raise ConnectionError("database unavailable")

    writer = BufferedWriter[int](write_batch, name="test-outage", low_watermark=10, flush_interval_seconds=60.0)

    try:
        for item in (1, 2, 3):
            writer.write(item)
            with pytest.raises(RuntimeError):
                writer.flush()
        available = True
        for item in (4, 5):
            writer.write(item)
            writer.flush()
    finally:
        writer.close()

    messages = [record.getMessage() for record in caplog.records]
    assert [record.levelname for record in caplog.records] == ["ERROR", "WARNING"]
    assert "dropping its batches" in messages[0]
    assert "recovered" in messages[1]


def test_buffered_writer_flush_from_its_own_worker_returns() -> None:
    """
    A write that flushes its own writer finishes. Log retention does this when the
    message being logged comes from the writer's worker thread.
    """
    written: list[list[int]] = []

    def write_batch(batch: list[int]) -> None:
        writer.flush(timeout_seconds=0.5)
        written.append(list(batch))

    writer = BufferedWriter[int](write_batch, name="test-reentrant", low_watermark=10, flush_interval_seconds=60.0)

    writer.write(1)
    writer.flush()
    writer.close()

    assert written == [[1]]
