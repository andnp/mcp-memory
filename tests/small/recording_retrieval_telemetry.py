from __future__ import annotations


class RecordingRetrievalTelemetry:
    """Keeps retrieval telemetry events in memory so tests can assert what the service recorded."""

    def __init__(self) -> None:
        self.events: list[tuple[str, str, str]] = []

    def record_search(self, **kwargs: object) -> None:
        caller_kind = str(kwargs["caller_kind"])
        surfaced_ids = kwargs["surfaced_memory_ids"]
        assert isinstance(surfaced_ids, list)
        self.events.extend(("search", caller_kind, str(memory_id)) for memory_id in surfaced_ids)

    def record_read(self, **kwargs: object) -> None:
        self.events.append(("read", str(kwargs["caller_kind"]), str(kwargs["memory_id"])))

    def flush(self) -> None:
        return None
