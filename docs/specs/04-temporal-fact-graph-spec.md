# Specification: Temporal Fact Graph (Relational)

**Status:** Active

## 1. Overview
The memory graph is represented by explicit typed rows in the `links` table.

This allows:
- lineage tracking through `SUPERSEDES`
- dependency tracking through explicit typed links
- progressive historical discovery through `read_memory_records`
- durable relationships independent of memory titles or markdown syntax

## 2. Current Relationship Model

### 2.1 Storage
Relationships live in Postgres.

- `source_id`
- `target_id`
- `type`
- `context`

### 2.2 Active Retrieval Behavior
- `search_memory_records` hides superseded memories by default
- `read_memory_records` returns compact records by default
- relationship and supersession details remain available through management inspection

### 2.3 Current Link Authoring Boundary
The runtime stores typed links relationally, but link authoring is not part of the minimal public MCP surface.

Current behavior:
- links may target another memory ID or an explicit `ext:` target
- link metadata is stored relationally, not inferred from markdown syntax
- lineage is primarily surfaced through reads, not through standalone graph-management tools

## 3. Current Typed Link Use Cases
Every link has one of these types; the code and the database reject any other:
- `SUPERSEDES`: the source replaces the target, which search then hides
- `AMENDS`: the source corrects or adds to the target
- `DEPENDS_ON`
- `CONTRADICTS`
- `SUPPORTS`
- `SPLIT_INTO`: from the original memory to one of its parts
- `RELATED_TO`: any other relationship, explained in the link's context

## 4. Current Non-Goals
The current runtime does **not** assume:
- wikilink parsing
- graph-store sidecar persistence
- automatic graph-link inference as part of every write

## 5. Future Work
Possible future additions:
- Graph Linker agent
- Conflict Detector agent
- lineage-specific UI affordances
- recursive lineage traversal helpers
