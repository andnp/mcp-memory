from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from threading import Event, Lock
from time import time
from typing import Any, Iterator

from mcp_memory.application.ports import (
    CACHE_SCHEMA_VERSION,
    DEFAULT_SEARCH_POLICY_VERSION,
    SharedReadCacheInFlightSearch,
    SharedReadCacheProjectionEntry,
    SharedReadCacheProjectionUpsert,
    SharedReadCacheReadEntry,
    SharedReadCacheSearchRequest,
)
from mcp_memory.utils.sqlite_timeouts import (
    SQLITE_BUSY_TIMEOUT_MILLISECONDS,
    SQLITE_BUSY_TIMEOUT_SECONDS,
)

logger = logging.getLogger(__name__)
_CACHE_SCHEMA_VERSION = CACHE_SCHEMA_VERSION
_CACHE_SEARCH_EPOCHS_FIELD = "_cache_search_epochs"
_RECENT_CACHE_METRICS_WINDOW_MINUTES = 15
_INFLIGHT_SEARCH_FOLLOWER_WAIT_TIMEOUT_SECONDS = 1.0
_METRIC_COLUMNS = (
    "search_requests",
    "fresh_exact_search_hits",
    "stale_exact_search_fallbacks",
    "projection_fallbacks",
    "read_requests",
    "validated_read_hits",
    "read_validation_mismatches",
    "read_validation_failures",
    "warmed_projection_rows",
)


@dataclass(frozen=True)
class SharedReadCacheRecentMetricsSnapshot:
    window_minutes: int = _RECENT_CACHE_METRICS_WINDOW_MINUTES
    search_requests: int = 0
    fresh_exact_search_hits: int = 0
    stale_exact_search_fallbacks: int = 0
    projection_fallbacks: int = 0
    read_requests: int = 0
    validated_read_hits: int = 0
    read_validation_mismatches: int = 0
    read_validation_failures: int = 0
    warmed_projection_rows: int = 0
    fresh_exact_search_hit_rate: float = 0.0
    stale_exact_search_fallback_rate: float = 0.0
    projection_fallback_rate: float = 0.0
    validated_read_hit_rate: float = 0.0
    read_validation_mismatch_rate: float = 0.0
    read_validation_failure_rate: float = 0.0


@dataclass(frozen=True)
class SharedReadCacheRecordThoughtOutboxEntry:
    outbox_id: int
    content: str
    workspace_id: str | None
    timestamp: float
    cached_at: float


@dataclass
class _SharedReadCacheInFlightSearchState:
    policy_version: str
    feature_fingerprint: str | None
    created_at: float = field(default_factory=time)
    completed: Event = field(default_factory=Event)
    payload: dict[str, Any] | None = None
    error: Exception | None = None
    purged: bool = False


class SharedReadCacheSearchPurgedError(RuntimeError):
    """Raised when a coalesced search is cancelled by cache policy purge."""


@dataclass(frozen=True)
class SharedReadCacheSearchPurgeResult:
    deleted_search_responses: int = 0
    cancelled_inflight_searches: int = 0


@dataclass(frozen=True)
class SharedReadCacheMetricsSnapshot:
    search_requests: int = 0
    fresh_exact_search_hits: int = 0
    stale_exact_search_fallbacks: int = 0
    projection_fallbacks: int = 0
    read_requests: int = 0
    validated_read_hits: int = 0
    read_validation_mismatches: int = 0
    read_validation_failures: int = 0
    warmed_projection_rows: int = 0
    cached_search_result_count: int = 0
    cached_read_record_count: int = 0
    cached_projection_count: int = 0
    fresh_exact_search_hit_rate: float = 0.0
    stale_exact_search_fallback_rate: float = 0.0
    projection_fallback_rate: float = 0.0
    validated_read_hit_rate: float = 0.0
    read_validation_mismatch_rate: float = 0.0
    read_validation_failure_rate: float = 0.0
    recent: SharedReadCacheRecentMetricsSnapshot = field(default_factory=SharedReadCacheRecentMetricsSnapshot)


class SharedReadCache:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._schema_ready = False
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._inflight_searches: dict[str, _SharedReadCacheInFlightSearchState] = {}
        self._inflight_searches_lock = Lock()
        self._initialize()

    def close(self) -> None:
        return None

    def enqueue_record_thought_outbox_entry(
        self,
        *,
        content: str,
        workspace_id: str | None,
        timestamp: float,
        max_entries: int,
    ) -> SharedReadCacheRecordThoughtOutboxEntry | None:
        try:
            with self._connect() as connection:
                cached_at = time()
                cursor = connection.execute(
                    """
                    INSERT INTO record_thought_outbox (content, workspace_id, timestamp, cached_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (content, workspace_id, timestamp, cached_at),
                )
                outbox_id = cursor.lastrowid
                if outbox_id is None:
                    raise RuntimeError("record_thought_outbox_insert_missing_rowid")
                count_row = connection.execute(
                    "SELECT COUNT(*) FROM record_thought_outbox",
                ).fetchone()
                entry_count = 0 if count_row is None else _coerce_int(count_row[0])
                overflow = max(entry_count - max_entries, 0)
                if overflow > 0:
                    connection.execute(
                        """
                        DELETE FROM record_thought_outbox
                        WHERE id IN (
                            SELECT id
                            FROM record_thought_outbox
                            ORDER BY cached_at ASC, id ASC
                            LIMIT ?
                        )
                        """,
                        (overflow,),
                    )
                connection.commit()
        except Exception:
            logger.warning("Shared read cache writeback outbox write failed", exc_info=True)
            return None
        return SharedReadCacheRecordThoughtOutboxEntry(
            outbox_id=int(outbox_id),
            content=content,
            workspace_id=workspace_id,
            timestamp=timestamp,
            cached_at=cached_at,
        )

    def list_record_thought_outbox_entries(
        self,
        *,
        limit: int,
    ) -> list[SharedReadCacheRecordThoughtOutboxEntry]:
        rows = self._fetchall(
            """
            SELECT id, content, workspace_id, timestamp, cached_at
            FROM record_thought_outbox
            ORDER BY cached_at ASC, id ASC
            LIMIT ?
            """,
            (limit,),
        )
        return [
            SharedReadCacheRecordThoughtOutboxEntry(
                outbox_id=_coerce_int(row[0]),
                content=str(row[1]),
                workspace_id=None if row[2] is None else str(row[2]),
                timestamp=float(row[3]),
                cached_at=float(row[4]),
            )
            for row in rows
        ]

    def delete_record_thought_outbox_entries(self, outbox_ids: list[int]) -> None:
        normalized_ids = [outbox_id for outbox_id in outbox_ids if isinstance(outbox_id, int) and outbox_id > 0]
        if not normalized_ids:
            return
        placeholders = ",".join("?" for _ in normalized_ids)
        self._execute(
            f"DELETE FROM record_thought_outbox WHERE id IN ({placeholders})",
            tuple(normalized_ids),
        )

    def count_record_thought_outbox_entries(self) -> int:
        row = self._fetchone("SELECT COUNT(*) FROM record_thought_outbox", ())
        return 0 if row is None else _coerce_int(row[0])

    def load_search_response(self, request: SharedReadCacheSearchRequest) -> dict[str, Any] | None:
        row = self._fetch_search_row(request, "payload_json")
        if row is None:
            return None
        return self._decode_payload(row[0])

    def _fetch_search_row(
        self,
        request: SharedReadCacheSearchRequest,
        columns: str,
    ) -> Any:
        keys = [self._search_cache_key(request)]
        if (
            request.policy_version == DEFAULT_SEARCH_POLICY_VERSION
            and request.feature_fingerprint is None
        ):
            keys.append(self._legacy_search_cache_key(request))
        if request.ranking_workspace_id is None and request.workspace_id is not None:
            keys.append(
                self._search_cache_key(
                    replace(request, ranking_workspace_id=request.workspace_id)
                )
            )
        row = None
        for key in dict.fromkeys(keys):
            row = self._fetchone(
                f"SELECT {columns} FROM cached_search_results WHERE cache_key = ?",
                (key,),
            )
            if row is not None:
                return row
        return None

    def load_fresh_search_response(
        self,
        request: SharedReadCacheSearchRequest,
        *,
        ttl_seconds: float,
    ) -> dict[str, Any] | None:
        row = self._fetch_search_row(
            request, "payload_json, cached_at, search_epochs_json"
        )
        if row is None:
            return None
        payload_json, cached_at, search_epochs_json = row
        if not isinstance(cached_at, int | float):
            return None
        if time() - float(cached_at) > ttl_seconds:
            return None
        payload = self._decode_payload(payload_json)
        search_epochs = self._decode_search_epochs(search_epochs_json)
        if payload is not None and search_epochs is not None:
            payload[_CACHE_SEARCH_EPOCHS_FIELD] = search_epochs
        return payload

    def store_search_response(
        self,
        request: SharedReadCacheSearchRequest,
        payload: dict[str, Any],
        *,
        inflight_search: SharedReadCacheInFlightSearch | None = None,
    ) -> None:
        params_json = self._serialize_json(request.normalized_params())
        cache_key = self._search_cache_key(request)
        stored_payload = dict(payload)
        search_epochs = stored_payload.pop(_CACHE_SEARCH_EPOCHS_FIELD, None)
        search_epochs_json = (
            self._serialize_json(search_epochs)
            if isinstance(search_epochs, dict)
            else None
        )
        lock_context = (
            self._inflight_searches_lock
            if inflight_search is not None
            else nullcontext()
        )
        with lock_context:
            if inflight_search is not None:
                current = self._inflight_searches.get(cache_key)
                if (
                    current is None
                    or current is not inflight_search._state
                    or current.purged
                ):
                    return
            self._execute(
                """
                INSERT INTO cached_search_results (
                    cache_key, params_json, payload_json, search_epochs_json, cached_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    params_json = excluded.params_json,
                    payload_json = excluded.payload_json,
                    search_epochs_json = excluded.search_epochs_json,
                    cached_at = excluded.cached_at
                """,
                (
                    cache_key,
                    params_json,
                    self._serialize_json(stored_payload),
                    search_epochs_json,
                    time(),
                ),
            )

    def begin_inflight_search(self, request: SharedReadCacheSearchRequest) -> SharedReadCacheInFlightSearch:
        cache_key = self._search_cache_key(request)
        with self._inflight_searches_lock:
            state = self._inflight_searches.get(cache_key)
            if state is None:
                state = _SharedReadCacheInFlightSearchState(
                    policy_version=request.policy_version,
                    feature_fingerprint=request.feature_fingerprint,
                )
                self._inflight_searches[cache_key] = state
                return SharedReadCacheInFlightSearch(cache_key=cache_key, is_leader=True, _state=state)
        return SharedReadCacheInFlightSearch(cache_key=cache_key, is_leader=False, _state=state)

    def wait_for_inflight_search(self, entry: SharedReadCacheInFlightSearch) -> dict[str, Any]:
        if not entry._state.completed.wait(timeout=_INFLIGHT_SEARCH_FOLLOWER_WAIT_TIMEOUT_SECONDS):
            with self._inflight_searches_lock:
                current = self._inflight_searches.get(entry.cache_key)
                if (
                    current is not None
                    and current is entry._state
                    and current.payload is None
                    and current.error is None
                    and not current.completed.is_set()
                    and (time() - current.created_at) >= _INFLIGHT_SEARCH_FOLLOWER_WAIT_TIMEOUT_SECONDS
                ):
                    self._inflight_searches.pop(entry.cache_key, None)
            raise TimeoutError("Timed out waiting for in-flight shared read-cache search")
        if entry._state.payload is not None:
            return entry._state.payload
        if entry._state.error is not None:
            raise entry._state.error
        raise RuntimeError("In-flight search completed without payload or error")

    def finish_inflight_search(
        self,
        entry: SharedReadCacheInFlightSearch,
        *,
        payload: dict[str, Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        with self._inflight_searches_lock:
            if not entry._state.purged:
                entry._state.payload = payload
                entry._state.error = error
                entry._state.completed.set()
            current = self._inflight_searches.get(entry.cache_key)
            if current is entry._state:
                self._inflight_searches.pop(entry.cache_key, None)

    def purge_search_responses(
        self,
        *,
        policy_version: str | None = None,
        feature_fingerprint: str | None = None,
    ) -> SharedReadCacheSearchPurgeResult:
        """Purge derivative search responses without touching read-side caches.

        Omitting both identity fields purges every search response. Supplying a
        policy version purges that exact policy identity, including its optional
        feature fingerprint. A fingerprint without a policy version is invalid.
        """
        if policy_version is None and feature_fingerprint is not None:
            raise ValueError("feature_fingerprint requires policy_version")

        cancelled_inflight_searches = 0
        with self._inflight_searches_lock:
            matching_keys = [
                cache_key
                for cache_key, state in self._inflight_searches.items()
                if _search_policy_matches(
                    policy_version=policy_version,
                    feature_fingerprint=feature_fingerprint,
                    state_policy_version=state.policy_version,
                    state_feature_fingerprint=state.feature_fingerprint,
                )
            ]
            for cache_key in matching_keys:
                state = self._inflight_searches.pop(cache_key)
                state.purged = True
                state.error = SharedReadCacheSearchPurgedError(
                    "In-flight shared read-cache search purged by policy change"
                )
                state.completed.set()
                cancelled_inflight_searches += 1

            with self._connect() as connection:
                if policy_version is None:
                    cursor = connection.execute("DELETE FROM cached_search_results")
                else:
                    rows = connection.execute(
                        "SELECT cache_key, params_json FROM cached_search_results"
                    ).fetchall()
                    keys = [
                        str(row[0])
                        for row in rows
                        if _serialized_search_policy_matches(
                            row[1],
                            policy_version=policy_version,
                            feature_fingerprint=feature_fingerprint,
                        )
                    ]
                    if not keys:
                        cursor = None
                    else:
                        placeholders = ",".join("?" for _ in keys)
                        cursor = connection.execute(
                            f"DELETE FROM cached_search_results WHERE cache_key IN ({placeholders})",
                            tuple(keys),
                        )
                connection.commit()

        return SharedReadCacheSearchPurgeResult(
            deleted_search_responses=0 if cursor is None else max(cursor.rowcount, 0),
            cancelled_inflight_searches=cancelled_inflight_searches,
        )

    def load_read_entry(self, memory_id: str) -> SharedReadCacheReadEntry | None:
        row = self._fetchone(
            "SELECT payload_json, validation_token FROM cached_memory_records WHERE memory_id = ?",
            (memory_id,),
        )
        if row is None:
            return None
        payload = self._decode_payload(row[0])
        if payload is None:
            return None
        validation_token = row[1]
        return SharedReadCacheReadEntry(
            payload=payload,
            validation_token=validation_token if isinstance(validation_token, str) else None,
        )

    def load_read_response(self, memory_id: str) -> dict[str, Any] | None:
        entry = self.load_read_entry(memory_id)
        return None if entry is None else entry.payload

    def store_read_response(
        self,
        memory_id: str,
        payload: dict[str, Any],
        *,
        validation_token: str | None = None,
    ) -> None:
        self._execute(
            """
            INSERT INTO cached_memory_records (memory_id, payload_json, validation_token, cached_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(memory_id) DO UPDATE SET
                payload_json = excluded.payload_json,
                validation_token = excluded.validation_token,
                cached_at = excluded.cached_at
            """,
            (memory_id, self._serialize_json(payload), validation_token, time()),
        )

    def load_projection_entry(self, memory_id: str) -> SharedReadCacheProjectionEntry | None:
        row = self._fetchone(
            "SELECT payload_json, validation_token, cached_at FROM cached_memory_projections WHERE memory_id = ?",
            (memory_id,),
        )
        if row is None:
            return None
        return self._projection_entry_from_row(memory_id, row)

    def load_projection_entries(self, memory_ids: list[str]) -> list[SharedReadCacheProjectionEntry]:
        normalized_ids = [memory_id for memory_id in memory_ids if isinstance(memory_id, str) and memory_id]
        if not normalized_ids:
            return []
        placeholders = ",".join("?" for _ in normalized_ids)
        rows = self._fetchall(
            (
                "SELECT memory_id, payload_json, validation_token, cached_at "
                f"FROM cached_memory_projections WHERE memory_id IN ({placeholders})"
            ),
            tuple(normalized_ids),
        )
        entries_by_id = {
            entry.memory_id: entry
            for entry in (
                self._projection_entry_from_row(str(row[0]), row[1:])
                for row in rows
            )
            if entry is not None
        }
        return [entries_by_id[memory_id] for memory_id in normalized_ids if memory_id in entries_by_id]

    def search_projection_payloads(
        self,
        request: SharedReadCacheSearchRequest,
    ) -> list[dict[str, Any]]:
        return [
            entry.payload
            for entry in self.search_projection_entries(request, limit=request.limit)
        ]

    def search_projection_entries(
        self,
        request: SharedReadCacheSearchRequest,
        *,
        limit: int | None = None,
    ) -> list[SharedReadCacheProjectionEntry]:
        query_tokens = _projection_query_tokens(request.query)
        if not query_tokens or request.limit <= 0:
            return []
        rows = self._fetchall(
            "SELECT memory_id, payload_json, validation_token, cached_at FROM cached_memory_projections",
            (),
        )
        matches: list[tuple[int, float, str, SharedReadCacheProjectionEntry]] = []
        for row in rows:
            entry = self._projection_entry_from_row(str(row[0]), row[1:])
            if entry is None or entry.validation_token is None:
                continue
            if not _projection_matches_request(entry.payload, request):
                continue
            hit_count = _projection_hit_count(entry.payload, query_tokens)
            if hit_count <= 0:
                continue
            matches.append((hit_count, entry.cached_at, entry.memory_id, entry))
        matches.sort(key=lambda item: (-item[0], -item[1], item[2]))
        if limit is not None:
            matches = matches[:limit]
        return [entry for _hit_count, _cached_at, _memory_id, entry in matches]

    def store_projection_entries(self, entries: list[SharedReadCacheProjectionUpsert]) -> None:
        if not entries:
            return
        serialized_entries = [
            (entry.memory_id, self._serialize_json(entry.payload), entry.validation_token, time())
            for entry in entries
            if entry.memory_id
        ]
        if not serialized_entries:
            return
        self._executemany(
            """
            INSERT INTO cached_memory_projections (memory_id, payload_json, validation_token, cached_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(memory_id) DO UPDATE SET
                payload_json = excluded.payload_json,
                validation_token = excluded.validation_token,
                cached_at = excluded.cached_at
            """,
            serialized_entries,
        )

    def delete_projection_entries(self, memory_ids: list[str]) -> None:
        normalized_ids = [memory_id for memory_id in memory_ids if isinstance(memory_id, str) and memory_id]
        if not normalized_ids:
            return
        placeholders = ",".join("?" for _ in normalized_ids)
        self._execute(
            f"DELETE FROM cached_memory_projections WHERE memory_id IN ({placeholders})",
            tuple(normalized_ids),
        )

    def invalidate_for_mutation(self, memory_ids: list[str]) -> None:
        """Drop derivative entries after an authoritative semantic mutation.

        Exact-query responses are corpus-wide projections, so there is no safe
        per-memory key to invalidate.  Clearing them makes a committed
        mutation visible to the next public search; stale responses remain
        available only to the explicit error fallback path until this point.
        """
        normalized_ids = [memory_id for memory_id in memory_ids if isinstance(memory_id, str) and memory_id]
        with self._connect() as connection:
            if normalized_ids:
                placeholders = ",".join("?" for _ in normalized_ids)
                connection.execute(
                    f"DELETE FROM cached_memory_records WHERE memory_id IN ({placeholders})",
                    tuple(normalized_ids),
                )
                connection.execute(
                    f"DELETE FROM cached_memory_projections WHERE memory_id IN ({placeholders})",
                    tuple(normalized_ids),
                )
            connection.execute("DELETE FROM cached_search_results")
            connection.commit()

    def increment_metric(self, metric_name: str, *, amount: int = 1) -> None:
        if metric_name not in _METRIC_COLUMNS or amount <= 0:
            return
        bucket_start_minute = _bucket_start_minute(time())
        self._execute_script(
            f"""
            INSERT INTO cache_metric_minute_buckets (bucket_start_minute, {metric_name})
            VALUES ({bucket_start_minute}, {amount})
            ON CONFLICT(bucket_start_minute) DO UPDATE SET
                {metric_name} = {metric_name} + {amount};

            UPDATE cache_metrics SET {metric_name} = {metric_name} + {amount} WHERE singleton = 1;
            """
        )

    def get_metrics_snapshot(self, *, now: float | None = None) -> SharedReadCacheMetricsSnapshot:
        row = self._fetchone(
            (
                "SELECT "
                "search_requests, fresh_exact_search_hits, stale_exact_search_fallbacks, projection_fallbacks, "
                "read_requests, validated_read_hits, read_validation_mismatches, read_validation_failures, "
                "warmed_projection_rows, "
                "(SELECT COUNT(*) FROM cached_search_results) AS cached_search_result_count, "
                "(SELECT COUNT(*) FROM cached_memory_records) AS cached_read_record_count, "
                "(SELECT COUNT(*) FROM cached_memory_projections) AS cached_projection_count "
                "FROM cache_metrics WHERE singleton = 1"
            ),
            (),
        )
        if row is None:
            return SharedReadCacheMetricsSnapshot()

        recent_snapshot = self.get_recent_metrics_snapshot(now=now)
        snapshot = SharedReadCacheMetricsSnapshot(
            search_requests=_coerce_int(row[0]),
            fresh_exact_search_hits=_coerce_int(row[1]),
            stale_exact_search_fallbacks=_coerce_int(row[2]),
            projection_fallbacks=_coerce_int(row[3]),
            read_requests=_coerce_int(row[4]),
            validated_read_hits=_coerce_int(row[5]),
            read_validation_mismatches=_coerce_int(row[6]),
            read_validation_failures=_coerce_int(row[7]),
            warmed_projection_rows=_coerce_int(row[8]),
            cached_search_result_count=_coerce_int(row[9]),
            cached_read_record_count=_coerce_int(row[10]),
            cached_projection_count=_coerce_int(row[11]),
            recent=recent_snapshot,
        )
        return replace(
            snapshot,
            fresh_exact_search_hit_rate=_safe_rate(snapshot.fresh_exact_search_hits, snapshot.search_requests),
            stale_exact_search_fallback_rate=_safe_rate(snapshot.stale_exact_search_fallbacks, snapshot.search_requests),
            projection_fallback_rate=_safe_rate(snapshot.projection_fallbacks, snapshot.search_requests),
            validated_read_hit_rate=_safe_rate(snapshot.validated_read_hits, snapshot.read_requests),
            read_validation_mismatch_rate=_safe_rate(snapshot.read_validation_mismatches, snapshot.read_requests),
            read_validation_failure_rate=_safe_rate(snapshot.read_validation_failures, snapshot.read_requests),
        )

    def get_recent_metrics_snapshot(
        self,
        *,
        now: float | None = None,
        window_minutes: int = _RECENT_CACHE_METRICS_WINDOW_MINUTES,
    ) -> SharedReadCacheRecentMetricsSnapshot:
        effective_window_minutes = max(window_minutes, 1)
        bucket_end = _bucket_start_minute(time() if now is None else now)
        bucket_start = bucket_end - ((effective_window_minutes - 1) * 60)
        row = self._fetchone(
            (
                "SELECT "
                "COALESCE(SUM(search_requests), 0), "
                "COALESCE(SUM(fresh_exact_search_hits), 0), "
                "COALESCE(SUM(stale_exact_search_fallbacks), 0), "
                "COALESCE(SUM(projection_fallbacks), 0), "
                "COALESCE(SUM(read_requests), 0), "
                "COALESCE(SUM(validated_read_hits), 0), "
                "COALESCE(SUM(read_validation_mismatches), 0), "
                "COALESCE(SUM(read_validation_failures), 0), "
                "COALESCE(SUM(warmed_projection_rows), 0) "
                "FROM cache_metric_minute_buckets "
                "WHERE bucket_start_minute >= ? AND bucket_start_minute <= ?"
            ),
            (bucket_start, bucket_end),
        )
        if row is None:
            return SharedReadCacheRecentMetricsSnapshot(window_minutes=effective_window_minutes)

        snapshot = SharedReadCacheRecentMetricsSnapshot(
            window_minutes=effective_window_minutes,
            search_requests=_coerce_int(row[0]),
            fresh_exact_search_hits=_coerce_int(row[1]),
            stale_exact_search_fallbacks=_coerce_int(row[2]),
            projection_fallbacks=_coerce_int(row[3]),
            read_requests=_coerce_int(row[4]),
            validated_read_hits=_coerce_int(row[5]),
            read_validation_mismatches=_coerce_int(row[6]),
            read_validation_failures=_coerce_int(row[7]),
            warmed_projection_rows=_coerce_int(row[8]),
        )
        return replace(
            snapshot,
            fresh_exact_search_hit_rate=_safe_rate(snapshot.fresh_exact_search_hits, snapshot.search_requests),
            stale_exact_search_fallback_rate=_safe_rate(snapshot.stale_exact_search_fallbacks, snapshot.search_requests),
            projection_fallback_rate=_safe_rate(snapshot.projection_fallbacks, snapshot.search_requests),
            validated_read_hit_rate=_safe_rate(snapshot.validated_read_hits, snapshot.read_requests),
            read_validation_mismatch_rate=_safe_rate(snapshot.read_validation_mismatches, snapshot.read_requests),
            read_validation_failure_rate=_safe_rate(snapshot.read_validation_failures, snapshot.read_requests),
        )

    def _initialize(self) -> None:
        self._execute_script(
            """
            CREATE TABLE IF NOT EXISTS cached_search_results (
                cache_key TEXT PRIMARY KEY,
                params_json TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                search_epochs_json TEXT,
                cached_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS cached_memory_records (
                memory_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                validation_token TEXT,
                cached_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS cached_memory_projections (
                memory_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                validation_token TEXT,
                cached_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS record_thought_outbox (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                workspace_id TEXT,
                timestamp REAL NOT NULL,
                cached_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS cache_metrics (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                search_requests INTEGER NOT NULL DEFAULT 0,
                fresh_exact_search_hits INTEGER NOT NULL DEFAULT 0,
                stale_exact_search_fallbacks INTEGER NOT NULL DEFAULT 0,
                projection_fallbacks INTEGER NOT NULL DEFAULT 0,
                read_requests INTEGER NOT NULL DEFAULT 0,
                validated_read_hits INTEGER NOT NULL DEFAULT 0,
                read_validation_mismatches INTEGER NOT NULL DEFAULT 0,
                read_validation_failures INTEGER NOT NULL DEFAULT 0,
                warmed_projection_rows INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS cache_metric_minute_buckets (
                bucket_start_minute INTEGER PRIMARY KEY,
                search_requests INTEGER NOT NULL DEFAULT 0,
                fresh_exact_search_hits INTEGER NOT NULL DEFAULT 0,
                stale_exact_search_fallbacks INTEGER NOT NULL DEFAULT 0,
                projection_fallbacks INTEGER NOT NULL DEFAULT 0,
                read_requests INTEGER NOT NULL DEFAULT 0,
                validated_read_hits INTEGER NOT NULL DEFAULT 0,
                read_validation_mismatches INTEGER NOT NULL DEFAULT 0,
                read_validation_failures INTEGER NOT NULL DEFAULT 0,
                warmed_projection_rows INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS cache_schema_metadata (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                schema_version INTEGER NOT NULL
            );

            INSERT INTO cache_metrics (singleton)
            VALUES (1)
            ON CONFLICT(singleton) DO NOTHING;
            """
        )
        self._ensure_column("cached_memory_records", "validation_token", "TEXT")
        self._ensure_column("cached_memory_projections", "validation_token", "TEXT")
        self._ensure_column("cached_search_results", "search_epochs_json", "TEXT")
        self._ensure_schema_version()

    def _ensure_schema_version(self) -> None:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT schema_version FROM cache_schema_metadata WHERE singleton = 1"
                ).fetchone()
                if row is None or int(row[0]) != _CACHE_SCHEMA_VERSION:
                    connection.execute("DELETE FROM cached_search_results")
                    connection.execute("DELETE FROM cached_memory_records")
                    connection.execute("DELETE FROM cached_memory_projections")
                    connection.execute(
                        """
                        INSERT INTO cache_schema_metadata (singleton, schema_version)
                        VALUES (1, ?)
                        ON CONFLICT(singleton) DO UPDATE SET
                            schema_version = excluded.schema_version
                        """,
                        (_CACHE_SCHEMA_VERSION,),
                    )
                connection.commit()
        except Exception:
            logger.warning("Shared read cache schema version check failed", exc_info=True)
            return
        self._schema_ready = True

    def _search_cache_key(self, request: SharedReadCacheSearchRequest) -> str:
        normalized = self._serialize_json(request.normalized_params())
        return sha256(normalized.encode("utf-8")).hexdigest()

    def _legacy_search_cache_key(self, request: SharedReadCacheSearchRequest) -> str:
        normalized_params = dict(request.normalized_params())
        normalized_params.pop("ranking_workspace_id", None)
        normalized = self._serialize_json(normalized_params)
        return sha256(normalized.encode("utf-8")).hexdigest()

    def _execute_script(self, script: str) -> None:
        try:
            with self._connect() as connection:
                connection.executescript(script)
        except Exception:
            logger.warning("Shared read cache schema initialization failed", exc_info=True)

    def _ensure_column(self, table_name: str, column_name: str, column_definition: str) -> None:
        try:
            with self._connect() as connection:
                columns = {
                    str(row["name"])
                    for row in connection.execute(f"PRAGMA table_info({table_name})").fetchall()
                }
                if column_name in columns:
                    return
                connection.execute(
                    f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_definition}"
                )
                connection.commit()
        except Exception:
            logger.warning(
                "Shared read cache schema migration failed for %s.%s",
                table_name,
                column_name,
                exc_info=True,
            )

    def _execute(self, query: str, params: tuple[object, ...]) -> None:
        if not self._schema_ready:
            return
        try:
            with self._connect() as connection:
                connection.execute(query, params)
                connection.commit()
        except Exception:
            logger.warning("Shared read cache write failed", exc_info=True)

    def _executemany(self, query: str, params: Sequence[tuple[object, ...]]) -> None:
        if not self._schema_ready:
            return
        try:
            with self._connect() as connection:
                connection.executemany(query, params)
                connection.commit()
        except Exception:
            logger.warning("Shared read cache write failed", exc_info=True)

    def _fetchone(self, query: str, params: tuple[object, ...]) -> tuple[Any, ...] | None:
        if not self._schema_ready:
            return None
        try:
            with self._connect() as connection:
                row = connection.execute(query, params).fetchone()
        except Exception:
            logger.warning("Shared read cache read failed", exc_info=True)
            return None
        return tuple(row) if row is not None else None

    def _fetchall(self, query: str, params: tuple[object, ...]) -> list[tuple[Any, ...]]:
        if not self._schema_ready:
            return []
        try:
            with self._connect() as connection:
                rows = connection.execute(query, params).fetchall()
        except Exception:
            logger.warning("Shared read cache read failed", exc_info=True)
            return []
        return [tuple(row) for row in rows]

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(
            str(self._db_path),
            timeout=SQLITE_BUSY_TIMEOUT_SECONDS,
        )
        connection.execute("PRAGMA journal_mode=WAL;")
        connection.execute("PRAGMA synchronous=NORMAL;")
        connection.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MILLISECONDS};")
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    def _decode_payload(self, payload_json: Any) -> dict[str, Any] | None:
        if not isinstance(payload_json, str):
            return None
        try:
            payload = json.loads(payload_json)
        except (TypeError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None

    def _decode_search_epochs(self, epochs_json: Any) -> dict[str, int] | None:
        if not isinstance(epochs_json, str):
            return None
        try:
            epochs = json.loads(epochs_json)
        except (TypeError, ValueError):
            return None
        if not isinstance(epochs, dict):
            return None
        if any(
            not isinstance(epochs.get(lane), int)
            or isinstance(epochs.get(lane), bool)
            for lane in ("keyword", "vector", "graph")
        ):
            return None
        return {lane: int(epochs[lane]) for lane in ("keyword", "vector", "graph")}

    def _projection_entry_from_row(
        self,
        memory_id: str,
        row: tuple[Any, ...],
    ) -> SharedReadCacheProjectionEntry | None:
        payload = self._decode_payload(row[0])
        cached_at = row[2]
        if payload is None or not isinstance(cached_at, int | float):
            return None
        validation_token = row[1]
        return SharedReadCacheProjectionEntry(
            memory_id=memory_id,
            payload=payload,
            validation_token=validation_token if isinstance(validation_token, str) else None,
            cached_at=float(cached_at),
        )

    def _serialize_json(self, value: object) -> str:
        return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _projection_query_tokens(query: str) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for token in re.findall(r"[a-z0-9]+", query.lower()):
        if token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    return tokens


def _search_policy_matches(
    *,
    policy_version: str | None,
    feature_fingerprint: str | None,
    state_policy_version: str,
    state_feature_fingerprint: str | None,
) -> bool:
    if policy_version is None:
        return True
    return (
        state_policy_version == policy_version
        and state_feature_fingerprint == feature_fingerprint
    )


def _serialized_search_policy_matches(
    params_json: Any,
    *,
    policy_version: str,
    feature_fingerprint: str | None,
) -> bool:
    if not isinstance(params_json, str):
        return False
    try:
        params = json.loads(params_json)
    except (TypeError, ValueError):
        return False
    if not isinstance(params, dict):
        return False
    return (
        params.get("policy_version", DEFAULT_SEARCH_POLICY_VERSION) == policy_version
        and params.get("feature_fingerprint") == feature_fingerprint
    )


def _projection_matches_request(
    payload: dict[str, Any],
    request: SharedReadCacheSearchRequest,
) -> bool:
    if request.workspace_id is not None:
        workspace_ids = payload.get("workspace_ids")
        if not isinstance(workspace_ids, list) or request.workspace_id not in workspace_ids:
            return False
    if request.memory_type is not None and payload.get("memory_type") != request.memory_type:
        return False
    status = payload.get("status")
    if request.status is not None and status != request.status:
        return False
    if not request.include_superseded and status == "superseded":
        return False
    return True


def _projection_hit_count(payload: dict[str, Any], query_tokens: list[str]) -> int:
    title = str(payload.get("title") or "").lower()
    summary = str(payload.get("summary") or "").lower()
    tags = [str(tag).lower() for tag in payload.get("tags", []) if isinstance(tag, str)]
    hit_count = 0
    for token in query_tokens:
        if token in title or token in summary or any(token in tag for tag in tags):
            hit_count += 1
    return hit_count


def _coerce_int(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        return int(value)
    return 0


def _safe_rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(numerator / denominator, 4)


def _bucket_start_minute(value: float) -> int:
    return int(value // 60) * 60
