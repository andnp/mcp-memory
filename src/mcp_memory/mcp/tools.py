from mcp.types import Tool


def get_memory_tools() -> list[Tool]:
    """Describe the public memory tools."""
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
    return tools
