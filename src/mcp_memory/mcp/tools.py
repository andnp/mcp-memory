from mcp.types import Tool

PUBLIC_MEMORY_TOOL_NAMES = frozenset(
    {
        "record_thought",
        "record_skill_observation",
        "resolve_skill_observation",
        "update_memory_record",
        "get_skill_review_ledger",
        "search_memory_records",
        "read_memory_records",
    }
)
SKILL_REVIEW_READ_ONLY_SCOPE = "skill_review_read_only"
SKILL_REVIEW_READ_ONLY_TOOLS = frozenset(
    {
        "get_skill_review_ledger",
        "search_memory_records",
        "read_memory_records",
    }
)
SKILL_REVIEW_WRITER_SCOPE = "skill_review_writer"
SKILL_REVIEW_WRITER_TOOLS = frozenset(
    {
        "record_skill_observation",
        "resolve_skill_observation",
        "commit_skill_review",
    }
)


def allowed_memory_tool_names(tool_scope: str | None = None) -> frozenset[str]:
    """Return the tool names permitted by an optional stdio scope."""
    if tool_scope is None:
        return PUBLIC_MEMORY_TOOL_NAMES
    if tool_scope == SKILL_REVIEW_READ_ONLY_SCOPE:
        return SKILL_REVIEW_READ_ONLY_TOOLS
    if tool_scope == SKILL_REVIEW_WRITER_SCOPE:
        return SKILL_REVIEW_WRITER_TOOLS
    if tool_scope not in {SKILL_REVIEW_READ_ONLY_SCOPE, SKILL_REVIEW_WRITER_SCOPE}:
        raise ValueError(f"unknown_memory_tool_scope: {tool_scope}")
    return frozenset()


def get_memory_tools(tool_scope: str | None = None) -> list[Tool]:
    """Describe public memory tools, optionally restricted to a scoped surface."""
    tools = [
        Tool(
            name="record_thought",
            description=(
                "Capture a durable working memory such as a finding, decision, anomaly, hypothesis, trade-off, "
                "or reusable next step. Prefer one self-contained thought with the conclusion, brief supporting "
                "evidence, and why it matters. Avoid routine play-by-play or status-only updates with no durable takeaway. "
                "Returns minimal status confirmation to save tokens."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                },
                "required": ["content"],
            },
        ),
        Tool(
            name="record_skill_observation",
            description=(
                "Record a reusable skill-improvement observation with explicit evidence, scope, and privacy classification."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "content": {"type": "string"},
                    "skill": {"type": "string"},
                    "observation_kind": {"type": "string"},
                    "privacy_classification": {"type": "string"},
                    "workspace_id": {"type": "string"},
                },
                "required": [
                    "title",
                    "summary",
                    "content",
                    "skill",
                    "observation_kind",
                    "privacy_classification",
                ],
            },
        ),
        Tool(
            name="resolve_skill_observation",
            description="Mark one skill observation as actioned, deferred, or verified with a concise resolution note.",
            input_schema={
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string"},
                    "resolution": {"type": "string", "enum": ["actioned", "deferred", "verified"]},
                    "note": {"type": "string"},
                },
                "required": ["memory_id", "resolution", "note"],
            },
        ),
        Tool(
            name="update_memory_record",
            description=(
                "Correct or retire a memory record you find wrong or stale. Pass memory_ref and at least one change; "
                "status can only be archived."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "memory_ref": {"type": "string"},
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "content": {"type": "string"},
                    "status": {"type": "string", "enum": ["archived"]},
                },
                "required": ["memory_ref"],
            },
        ),
        Tool(
            name="get_skill_review_ledger",
            description=(
                "Return a deterministic, summary-first page of the global open skill-observation ledger. "
                "Use the returned next_page_token until it is null; page tokens are bound to the snapshot_id."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "protocol_version": {"type": "integer", "const": 1},
                    "workspace_id": {"type": "string", "description": "Legacy field; ignored."},
                    "page_size": {"type": "integer", "minimum": 1, "maximum": 100},
                    "page_token": {"type": "string"},
                },
                "required": ["protocol_version"],
            },
        ),
        Tool(
            name="commit_skill_review",
            description="Commit an evidence-backed batch of skill observation dispositions atomically.",
            input_schema={
                "type": "object",
                "properties": {
                    "protocol_version": {"type": "integer", "const": 2},
                    "review_run_id": {"type": "string"},
                    "workspace_id": {"type": "string", "description": "Legacy field; ignored."},
                    "evidence": {
                        "type": "object",
                        "properties": {
                            "skills": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                            "source_hashes": {"type": "object"},
                            "deployment_status": {"type": "string", "const": "passed"},
                            "deployment_receipt_hash": {"type": "string"},
                            "ledger_snapshot_id": {"type": "string"},
                        },
                        "required": [
                            "skills",
                            "source_hashes",
                            "deployment_status",
                            "deployment_receipt_hash",
                            "ledger_snapshot_id",
                        ],
                    },
                    "dispositions": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "memory_id": {"type": "string"},
                                "outcome": {
                                    "type": "string",
                                    "enum": ["done", "bad"],
                                },
                                "note": {"type": "string"},
                            },
                            "required": ["memory_id", "outcome", "note"],
                        },
                    },
                },
                "required": [
                    "protocol_version",
                    "review_run_id",
                    "workspace_id",
                    "evidence",
                    "dispositions",
                ],
            },
        ),
        Tool(
            name="search_memory_records",
            description=(
                "Search relational memory records with summary-first results. "
                "Results use compact format (memory_ref, title, summary) to minimize tokens. "
                "Use summaries to choose promising memory_ref values, then read with read_memory_records. "
                "Omit `limit` unless you need a strict fixed cap; when omitted, search may return an adaptive number of high-confidence results."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional strict cap. Omit this unless you specifically need a fixed result count; omitted requests may return an adaptive number of high-confidence matches.",
                    },
                    "memory_type": {"type": "string"},
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="read_memory_records",
            description=(
                "Read up to 20 memory records by stable memory_refs in one call. "
                "Returns compact records plus a missing list."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "memory_refs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": 20,
                    },
                },
                "required": ["memory_refs"],
            },
        ),
    ]
    allowed = allowed_memory_tool_names(tool_scope)
    return [tool for tool in tools if tool.name in allowed]
