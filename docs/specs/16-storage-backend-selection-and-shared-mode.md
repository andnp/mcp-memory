# Architecture Decision Record: Postgres Storage and Shared-Mode Cache

**Status:** Active, partially implemented

## 1. Decision

`mcp-memory` stores all operational state in Postgres. The runtime has no storage backend selection.

- **Postgres** is the authoritative store for memory, tasks, and telemetry.
- A **local SQLite sidecar cache** may exist. It is derivative and non-authoritative. Its behavior is defined in spec 17.

Startup fails when Postgres is misconfigured, unreachable, or missing a driver. The runtime must not fall back to a local store.

## 2. Why

Postgres gives one authoritative store that several machines can reach.
Syncing a live SQLite database through file-sync tools is unsafe: it causes lock contention, sync-conflict artifacts, WAL/SHM interference, and corruption recovery work.
One backend keeps the authority rule simple: there is one store to reason about, back up, and repair.

## 3. Rules

1. Postgres is authoritative.
2. No hidden fallback to another store.
3. Cache or writeback must never silently fork history.
4. Workspace identity is metadata for ranking and analytics, not a storage tenancy boundary.
5. Local filesystem state is not a source of truth.

## 4. Runtime filesystem

The daemon runs locally. Sockets, logs, embeddings, and the cache sidecar under `.../memories/cache/shared_read_cache.sqlite3` are local support state.
Their presence does not make the local filesystem a second source of truth.

## 5. Cache and writeback

Spec 17 defines the cache boundary and current writeback behavior:

- `storage.cache.mode = "readonly"` enables readthrough and degraded cached search and read behavior.
- `storage.cache.mode = "writeback"` adds a durable local outbox for `record_thought` only.
- Broader offline mutation and generalized writeback are deferred.

## 6. Search

Postgres lexical search builds a weighted `tsvector` at query time over memories plus aggregated tags.
A dedicated search projection table remains a possible optimization if query-time construction becomes too expensive at realistic corpus sizes.
Semantic search does not require `pgvector`.

## 7. Operations

- Postgres owns durability, backup, and restore. The operator procedures are in `docs/postgres-shared-mode-runbook.md`.
- Health output reports cache mode, state, and path when the cache is enabled.
- Startup fails fast on invalid configuration or missing driver dependencies.

## 8. Existing SQLite data

`mcp-memory admin migrate-sqlite-to-postgres` is a one-time, one-way import from an existing SQLite store. Run it with `--dry-run` first.
It is the only supported path for SQLite data and is expected to be removed together with the SQLite stores.
There is no dual-write or active-active replication between the two stores.

## 9. Deferred work

- Writeback and replay beyond the `record_thought` outbox.
- Offline multi-writer conflict handling.
- Dual-write or active-active replication.
- `pgvector` as a required dependency.

## 10. Consequences

The authority rule covers the whole product. Operator docs describe Postgres directly.
Zero-config local operation without Postgres is no longer offered.
