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
                "`limit` is optional and defaults to 5."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional maximum number of results. Defaults to 5.",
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
