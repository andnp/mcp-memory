# Architecture Decision Record: Background Task Architecture

**Status:** Active

## 1. Context
The daemon runs background work while still needing to tolerate process restarts and short-lived client sessions.

## 2. Current Decision
Use the active backend's durable `tasks` store with a worker loop.

### Current Benefits
- durable enqueue before execution
- retry tracking
- failed-task visibility
- restart-safe background processing

SQLite remains the default local task backend.
In shared mode, Postgres stores the authoritative task queue and task-run records.

## 3. Current Task Lifecycle

### 3.1 Enqueue
- `record_thought` writes to `system1_journal`
- in shared Postgres `writeback` mode, `record_thought` may temporarily queue into a durable local outbox when the authoritative write fails with a timeout-ish/connectivity failure
- threshold logic enqueues ingest work
- the periodic reconciliation pass re-queues ingest when thoughts are pending and no ingest task is open, so an interrupted ingest run does not wait for the next recorded thought
- runtime bootstrap and the periodic reconciliation pass ensure recurring maintenance tasks exist, so a cancelled or lost one returns at its next due time unless maintenance is paused for idleness
- when local embeddings are enabled, ingest still runs as a durable task but may cluster pending thoughts into smaller semantic mini-batches before consolidation

### 3.1.1 Ingest Claim Semantics
- the ingest handler atomically claims a batch of pending `system1_journal` rows for one task before analysis
- a claimed row is terminal (`recoverable`) when a recorded mutation handled it, or when the model gave it an `ignored` verdict or a `matched_existing` verdict that names a `memory_id`; a `no_mutation` verdict never consumes a row because it can also mean the model could not read its batch; a `created` or `appended` verdict counts only when a tool call recorded that write
- a claimed row with no terminal evidence, or that fails before completion, is released back to `pending`
- a recorded write always takes precedence over a conflicting verdict; verdicts for rows the task did not claim are ignored
- backlog continuation runs while pending rows remain and the run consumed at least one entry
- worker startup releases orphaned claimed rows after recovering abandoned running tasks so thought batches do not strand permanently
- every claim increments `system1_journal.claim_count` and no release resets it; a row released because a daemon shutdown or provider error interrupted the run also counts, so the count measures claims, not verdicts

### 3.1.2 Current Agentic Maintenance Mode
- trusted maintenance agents may run through an internal MCP maintenance surface when an agentic provider is configured
- `memory-curator` is the canonical campaign for existing-memory content and graph cleanup. Its typed, verified execution path covers curator actions and specialist review routing.
- `ingest-system1` now also uses an agentic MCP path: it claims work through `internal_get_next_ingest_batch`, prefers ingest-specific append/create tools, and still relies on handler-owned claim finalization so journal safety is preserved outside the model loop
- ingest create mutations can enqueue summarize follow-up work directly from the internal tool layer, and append mutations can merge `workspace_ids` plus ingest lineage metadata (`appended_entry_ids`, `ingest_task_id`) without relying on prompt-only discipline
- split-oriented maintenance now stamps shared split-group and sibling metadata so later reads and cleanup passes can reconstruct the decomposition structure from either the parent or child side

### 3.2 Execute
- the daemon starts a runtime worker
- the worker claims ready tasks from the authoritative backend task store
- handlers process tasks, update status, and append immutable run logs to `task_runs`

### 3.3 Failure
- retries increment on failure
- tasks stop retrying after `max_retries`
- permanently failed tasks remain visible for inspection

### 3.4 Observability
- every execution attempt is logged in the authoritative backend via `task_runs`
- overview/dashboard and CLI stats read directly from those task-run records
- task recency, average duration, and compressed-line totals are derived from the run log
- the operator snapshot (`admin health`), the overview payload, and the dashboard attention panel share three pipeline alerts computed on read, not pushed: `thought_claim_loop` (a pending thought with more than 3 claims), `recurring_task_missing:<name>` (memory-curator or sweeper with no pending or running run for 15 minutes after its last terminal run, skipped while idle-paused and before its first run), and `ingest_backlog_unscheduled` (pending thoughts with no open ingest task in any workspace for 15 minutes after the later of the oldest pending thought and the last terminal ingest run)
- claim counts start at zero for thoughts already pending when the counter was added, so an existing loop alerts only after new claims

## 4.1 Daemon-Owned Support Loop
The `record_thought` writeback flusher is not a general durable task family.

- it is a daemon-owned support loop that runs only when shared Postgres mode enables `storage.cache.mode = "writeback"`
- it drains the local `record_thought` outbox back into the authoritative journal
- durable maintenance tasks remain in the normal task system

## 5. Current Implemented Task Families
- memory-curator (canonical existing-memory cleanup and curation campaign)
- ingest
- summarize
- sweeper

The historical cleanup names `deduplicator`, `fact-checker`, and `project-manager` remain recognizable for historical task-run records, but are no longer active recurring or independent manual campaigns. Manual requests for them redirect to `memory-curator`. The names `graph-linker`, `conflict-detector`, `defragmenter`, and `taxonomist` were removed and are rejected as `unknown_background_task`.

## 6. Current Non-Goals
The present runtime does **not** require:
- Huey
- reference-count-based shutdown semantics
- task-queue-level random scheduling
- always-on daemon behavior

Trusted maintenance agents may use a separate internal MCP surface for read/search/archive/append/merge operations; this surface is intentionally separate from the public assistant-facing MCP tool set. Existing-memory mutations enter through the verified `memory-curator` campaign, while ingest and sweeper remain separate runtime concerns.

That trusted surface is no longer hypothetical: it is now the active execution path for multiple maintenance agents in the shipped runtime.

## 7. Future Work
Potential future additions:
- richer selection policies for maintenance batches, including strategy roulette at the candidate-selection layer
- broader maintenance agent roster
- more explicit per-task observability in the dashboard
- lifecycle changes if the daemon transport model evolves

If strategy roulette is added, it should operate above the durable queue by selecting different seed batches for one maintenance run while preserving deterministic queue ordering, ingest fairness, and crash-safe claim finalization.

Recent product feedback also suggests a future compact per-task maintenance summary should show which internal MCP tools were used, whether shutdown required escalation, and which provider/task combination produced each mutation batch.

The current runtime may also evolve from the SQLite-backed embedding table to a more specialized local vector engine later, but the initial semantic layer intentionally stays embedded and local-first.
