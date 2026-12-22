from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from typing import Generic, TypeVar

logger = logging.getLogger(__name__)


ItemT = TypeVar("ItemT")


class BufferedWriter(Generic[ItemT]):
    def __init__(
        self,
        write_batch: Callable[[list[ItemT]], None],
        *,
        name: str,
        low_watermark: int = 1,
        high_watermark: int = 64,
        flush_interval_seconds: float = 0.05,
        max_queue_size: int | None = None,
    ) -> None:
        self._write_batch = write_batch
        self._name = name
        self._low_watermark = max(low_watermark, 1)
        self._high_watermark = max(high_watermark, self._low_watermark)
        self._flush_interval_seconds = max(flush_interval_seconds, 0.0)
        self._max_queue_size = None if max_queue_size is None else max(max_queue_size, self._high_watermark)
        self._condition = threading.Condition()
        self._pending: deque[ItemT] = deque()
        self._inflight_batches = 0
        self._flush_requested = False
        self._closed = False
        self._failed_batches = 0
        self._last_error: Exception | None = None
        self._failing = False
        self._worker = threading.Thread(
            target=self._run,
            name=f"buffered-writer:{name}",
            daemon=True,
        )
        self._worker.start()

    def write(self, item: ItemT) -> None:
        self.write_many([item])

    def write_many(self, items: Sequence[ItemT]) -> None:
        if not items:
            return
        with self._condition:
            self._raise_if_closed_locked()
            if self._max_queue_size is not None:
                while len(self._pending) + len(items) > self._max_queue_size and not self._closed:
                    self._condition.wait(timeout=self._flush_interval_seconds or None)
                    self._raise_if_closed_locked()
            self._pending.extend(items)
            if len(self._pending) >= self._low_watermark:
                self._condition.notify_all()

    def flush(self, *, timeout_seconds: float | None = None) -> None:
        # A log handler can flush from inside a write; the worker cannot wait for itself.
        if threading.current_thread() is self._worker:
            return
        deadline = None if timeout_seconds is None else time.monotonic() + max(timeout_seconds, 0.0)
        with self._condition:
            failed_before = self._failed_batches
            if not self._pending and self._inflight_batches == 0:
                return
            self._flush_requested = True
            self._condition.notify_all()
            while self._pending or self._inflight_batches > 0:
                remaining = None if deadline is None else max(deadline - time.monotonic(), 0.0)
                if remaining == 0.0:
                    raise TimeoutError(f"Timed out flushing buffered writer {self._name}")
                self._condition.wait(timeout=remaining)
            self._raise_failure_since_locked(failed_before)

    def close(self) -> None:
        worker: threading.Thread | None = None
        with self._condition:
            if self._closed:
                return
            self._flush_requested = True
            self._closed = True
            failed_before = self._failed_batches
            worker = self._worker
            self._condition.notify_all()
        assert worker is not None
        worker.join()
        with self._condition:
            self._raise_failure_since_locked(failed_before)

    def _run(self) -> None:
        while (batch := self._take_batch()) is not None:
            error: Exception | None = None
            try:
                self._write_batch(batch)
            except Exception as exc:
                error = exc
            self._report_health_change(error)
            with self._condition:
                if error is not None:
                    self._failed_batches += 1
                    self._last_error = error
                self._inflight_batches -= 1
                self._condition.notify_all()

    def _report_health_change(self, error: Exception | None) -> None:
        # Log only when the state changes: the runtime log is itself written through
        # a buffered writer, so a message per failed batch would feed the next one.
        if error is not None and not self._failing:
            logger.error("Buffered writer %s failed, dropping its batches: %s", self._name, error)
        elif error is None and self._failing:
            logger.warning("Buffered writer %s recovered after: %s", self._name, self._last_error)
        self._failing = error is not None

    def _take_batch(self) -> list[ItemT] | None:
        with self._condition:
            while True:
                if self._closed and not self._pending and self._inflight_batches == 0:
                    return None
                if self._pending and (
                    self._flush_requested
                    or len(self._pending) >= self._low_watermark
                    or self._flush_interval_seconds == 0.0
                ):
                    break
                if self._pending and self._flush_interval_seconds > 0.0:
                    self._condition.wait(timeout=self._flush_interval_seconds)
                    if self._pending:
                        break
                    continue
                self._condition.wait()
            batch_size = min(len(self._pending), self._high_watermark)
            batch = [self._pending.popleft() for _ in range(batch_size)]
            self._inflight_batches += 1
            self._flush_requested = self._flush_requested and bool(self._pending)
            self._condition.notify_all()
            return batch

    def _raise_if_closed_locked(self) -> None:
        if self._closed:
            raise RuntimeError(f"Buffered writer {self._name} is closed")

    def _raise_failure_since_locked(self, failed_before: int) -> None:
        if self._failed_batches > failed_before:
            raise RuntimeError(f"Buffered writer {self._name} failed") from self._last_error
