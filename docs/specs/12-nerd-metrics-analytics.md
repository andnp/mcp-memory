# Specification: Nerd Metrics Analytics

**Status:** Current contract for the shipped payload

**Scope:** Management API `/api/metrics/nerd`

## 1. Purpose

`/api/metrics/nerd` carries the analytics read by three dashboard pages, Retrieval, Selector Stats and Curation, and the quality drilldown read by the `admin quality-cleanup` command. The standalone Nerd page and its charts were removed, so the other sections that payload once carried (stats, alerts, distributions, timelines, lifecycle and growth trends, maintenance, graph topology, search quality, queue snapshot, route audit, provider policy, throughput) are no longer served.

## 2. Contract rules

### 2.1 Workspace scoping semantics

All sections in `/api/metrics/nerd` are scoped to the requesting runtime workspace.

- `workspace_id=None` means global scope.
- `workspace_id=<id>` means only memories visible in that workspace contribute to counts.
- A shared memory counts once in each of its workspace buckets, so `composition.by_workspace` can sum to more than the number of visible memories.

### 2.2 Empty-store behavior

- Empty stores return a valid payload.
- `composition.by_workspace` and `quality_drilldown.signals` return empty lists.
- `retrieval` and `curation` return their zeroed shapes.
- No section should raise or require special client handling.

## 3. Endpoint

`/api/metrics/nerd`

Request parameters:

- `window_hours`
- `bucket_minutes`
- `now` (test/debug override)

## 4. Payload

Top-level keys: `generated_at`, `window_hours`, `bucket_minutes`, `composition`, `quality_drilldown`, `retrieval`, `curation`.

### 4.1 `composition`

```text
composition: {
  by_workspace: CountBucket[]   # sorted by count descending, then key
}
```

### 4.2 `quality_drilldown`

```text
quality_drilldown: {
  signals: [{
    key: "trace_like_memory_count" | "generic_summary_count"
       | "untagged_observation_count" | "oversized_memory_count"
    label: str
    count: int
    records: QualityMemoryRow[]   # up to 12, most recently updated first
  }]
}
```

`admin quality-cleanup` reads each signal's `count` and `records`. The drilldown carries no producer attribution.

### 4.3 `retrieval`

```text
retrieval: {
  summary: {
    search_invocations: int
    search_hits: int
    zero_result_searches: int
    read_events: int
    unique_search_memories: int
    unique_read_memories: int
  }
  funnel: {
    search_hits: int
    converted_search_hits: int
    conversion_rate: float
  }
  by_caller_kind: RetrievalCallerKindRow[]
  top_query_families: RetrievalQueryFamilyRow[]
  top_zero_result_query_families: RetrievalQueryFamilyRow[]
  top_read_memories: RetrievalMemoryRow[]
  top_search_memories: RetrievalMemoryRow[]
  low_conversion_memories: RetrievalConversionMemoryRow[]
  top_tags: RetrievalTagRow[]
  tag_timelines: RetrievalTagTimeline[]
}
```

`RetrievalMemoryRow`:

- `memory_id: str`
- `title: str`
- `memory_type: str`
- `status: str`
- `tags: str[]`
- `read_count: int`
- `search_count: int`
- `total_count: int`
- `last_read_at: float | null`
- `last_search_at: float | null`

`RetrievalCallerKindRow`:

- `key: str`
- `label: str`
- `search_invocations: int`
- `search_hits: int`
- `zero_result_searches: int`
- `read_events: int`
- `total_events: int`

`RetrievalQueryFamilyRow`:

- `key: str`
- `label: str`
- `search_invocations: int`
- `search_hits: int`
- `zero_result_searches: int`
- `unique_search_memories: int`
- `converted_search_hits: int`
- `conversion_rate: float`

`RetrievalConversionMemoryRow`:

- `memory_id: str`
- `title: str`
- `memory_type: str`
- `status: str`
- `tags: str[]`
- `read_count: int`
- `search_count: int`
- `converted_search_count: int`
- `conversion_rate: float`
- `last_read_at: float | null`
- `last_search_at: float | null`

`RetrievalTagRow`:

- `key: str`
- `label: str`
- `read_count: int`
- `search_count: int`
- `total_count: int`

`RetrievalTagTimeline`:

- `key: str`
- `label: str`
- `read_buckets: TimeCountBucket[]`
- `search_buckets: TimeCountBucket[]`

Rules:

- Retrieval analytics are based on persisted tool-level events, not inferred from current memory stock alone.
- Searches are logged at the MCP service layer for both external and operator usage.
- A search with no hits still contributes to `summary.search_invocations` and `summary.zero_result_searches`.
- `top_read_memories` is capped at the top 100 visible memories by read-event count within the selected window.
- `top_search_memories` is capped at the top 100 visible memories by search-hit count within the selected window.
- `by_caller_kind` groups retrieval traffic by the MCP service caller path (for example `external` vs `internal`).
- `funnel` is an honest same-window approximation, not a session-perfect attribution model: a search hit counts as converted when that surfaced memory is later read within the selected window.
- `top_query_families` groups repeated search prompts by normalized query text (trimmed, whitespace-collapsed, case-folded), includes same-window converted-hit counts and conversion rate, and is capped at the top 25 query families by invocation count.
- `top_zero_result_query_families` is the zero-result-focused subset of query-family analytics for operator debugging.
- `low_conversion_memories` highlights surfaced memories with low same-window read-through, sorted from worst conversion toward healthier entries.
- `top_tags` is capped at the top 25 visible tags by combined retrieval activity.
- `tag_timelines` is capped at the top 10 visible tags by combined retrieval activity and uses event-time buckets, not memory creation-time approximations.
- Workspace scoping follows the retrieval event's originating workspace context and then filters to memories currently visible in the scoped request.

### 4.4 `curation`

Curation run, receipt, history and verified-yield rollups for the window. The Curation page reads these fields. The contract for what counts as a verified mutation lives in `19-curation-quality-and-family-ownership.md`.

## 5. Selector stats

Selector stats are served by their own endpoint, `/api/selector-stats`, not by this payload. The Selector Stats page reads `composition.by_workspace` from this payload only to populate its workspace scope picker.

## 6. Testing requirements

At minimum, backend verification must cover:

- empty-store shape
- workspace scoping for `composition.by_workspace`
- quality drilldown counts and record ordering for each signal
- retrieval event persistence for search-hit vs explicit-read separation
- zero-result search accounting
- caller-kind grouping for external vs internal retrieval traffic
- query-family grouping with normalized repeated search text and same-window converted-hit counts
- funnel math for converted search hits within the selected window
- zero-result query-family diagnostics
- low-conversion memory leaderboard ordering
- top-100 memory ranking for reads and search hits
- top-25 tag rollups and top-10 tag timelines
- API contract exposure under `/api/metrics/nerd`
