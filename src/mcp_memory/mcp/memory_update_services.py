"""Write services behind the public `update_memory_record` tool."""

from __future__ import annotations

from typing import Any

from mcp_memory.context import ApplicationContext
from mcp_memory.core.curation_policy import is_generic_summary
from mcp_memory.core.write_quality import memory_write_quality_error
from mcp_memory.serialization import internal_mutation_record_payload
from mcp_memory.toolkit.arg_validation import optional_object, optional_string, require_string, string_list

_OVERSIZED_MEMORY_WARNING_CHARS = 4_000


def internal_archive_memory_record_service(ctx: ApplicationContext, arguments: dict) -> dict:
    if ctx.repository is None:
        return {"status": "error", "error": "repository_not_initialized"}
    memory_id = require_string(arguments, "memory_id")
    updated = ctx.repository.update_memory(memory_id, status="archived")
    if updated is None:
        return {"status": "error", "error": "memory_not_found"}
    return {"status": "ok", "record": internal_mutation_record_payload(updated)}


def internal_update_memory_record_service(ctx: ApplicationContext, arguments: dict) -> dict:
    if ctx.repository is None:
        return {"status": "error", "error": "repository_not_initialized"}

    memory_id = require_string(arguments, "memory_id")
    record = ctx.repository.get_memory(memory_id)
    if record is None:
        return {"status": "error", "error": "memory_not_found"}

    updatable_fields = [
        "title",
        "content",
        "summary",
        "memory_type",
        "status",
        "workspace_ids",
        "tags",
        "metadata",
    ]
    if not any(field in arguments for field in updatable_fields):
        return {"status": "error", "error": "no_updates_requested"}

    requested_title = optional_string(arguments, "title") if "title" in arguments else None
    requested_content = optional_string(arguments, "content") if "content" in arguments else None
    requested_memory_type = optional_string(arguments, "memory_type") if "memory_type" in arguments else None
    title = requested_title if requested_title is not None else record.title
    content = requested_content if requested_content is not None else record.content
    summary = optional_string(arguments, "summary") if "summary" in arguments else record.summary
    memory_type = requested_memory_type if requested_memory_type is not None else record.type
    tags = string_list(arguments, "tags") if "tags" in arguments else record.tags

    quality_error = memory_write_quality_error(title=title, content=content, summary=summary)
    if quality_error is not None:
        return {"status": "error", "error": "low_value_memory_rejected", "detail": quality_error}
    warnings = _memory_write_quality_warnings(
        summary=summary,
        memory_type=memory_type,
        tags=tags,
        content=content,
    )

    updated = ctx.repository.update_memory(
        memory_id,
        title=optional_string(arguments, "title"),
        content=optional_string(arguments, "content"),
        summary=optional_string(arguments, "summary"),
        memory_type=optional_string(arguments, "memory_type"),
        status=optional_string(arguments, "status"),
        workspace_ids=string_list(arguments, "workspace_ids") if "workspace_ids" in arguments else None,
        tags=string_list(arguments, "tags") if "tags" in arguments else None,
        metadata=optional_object(arguments, "metadata") if "metadata" in arguments else None,
    )
    if updated is None:
        return {"status": "error", "error": "memory_not_found"}
    payload: dict[str, Any] = {"status": "ok", "record": internal_mutation_record_payload(updated)}
    if warnings:
        payload["warnings"] = warnings
    return payload


def _memory_write_quality_warnings(
    *,
    summary: str | None,
    memory_type: str,
    tags: list[str],
    content: str | None = None,
) -> list[str]:
    warnings: list[str] = []
    normalized_memory_type = memory_type.strip().lower()

    if summary is not None and is_generic_summary(summary):
        warnings.append("generic_summary")
    if normalized_memory_type == "observation" and not tags:
        warnings.append("observation_missing_tags")
    if content is not None and len(content.strip()) >= _OVERSIZED_MEMORY_WARNING_CHARS:
        warnings.append("memory_needs_split")
    return warnings
