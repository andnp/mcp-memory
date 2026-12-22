from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Callable
from typing import Any, cast

from mcp.types import TextContent

from mcp_memory.context import ApplicationContext
from mcp_memory.core.direct_mutation_evidence import (
    DirectMutationEvidence,
    entity_deltas_for_payload,
    reconcile_direct_mutation_evidence,
)

ToolService = Callable[..., Any]
ToolServiceResolver = Callable[[], dict[str, ToolService]]


def text_response(payload: dict) -> list[TextContent]:
    return [TextContent(type="text", text=json.dumps(payload, sort_keys=True))]


def _compact_public_success_payload(payload: dict) -> dict:
    if payload.get("status") != "ok":
        return payload
    return {key: value for key, value in payload.items() if key != "status"}


def _call_service_sync(
    service: Callable[..., dict],
    ctx: ApplicationContext,
    arguments: dict,
    *,
    compact_success: bool = False,
) -> list[TextContent]:
    try:
        payload = service(ctx, arguments)
        return text_response(
            _compact_public_success_payload(payload) if compact_success else payload
        )
    except FileNotFoundError as exc:
        return text_response(
            {"status": "error", "error": "file_not_found", "detail": str(exc)}
        )
    except (TypeError, ValueError) as exc:
        return text_response(
            {"status": "error", "error": "invalid_arguments", "detail": str(exc)}
        )


async def call_service(
    service: ToolService,
    ctx: ApplicationContext,
    arguments: dict,
    *,
    compact_success: bool = False,
) -> list[TextContent]:
    if inspect.iscoroutinefunction(service):
        try:
            payload = await service(ctx, arguments)
            return text_response(
                _compact_public_success_payload(payload)
                if compact_success
                else payload
            )
        except FileNotFoundError as exc:
            return text_response(
                {"status": "error", "error": "file_not_found", "detail": str(exc)}
            )
        except (TypeError, ValueError) as exc:
            return text_response(
                {"status": "error", "error": "invalid_arguments", "detail": str(exc)}
            )
    return await asyncio.to_thread(
        _call_service_sync,
        cast(Callable[..., dict], service),
        ctx,
        arguments,
        compact_success=compact_success,
    )


def _runtime_not_initialized_response(name: str) -> list[TextContent]:
    return text_response(
        {
            "status": "error",
            "error": "runtime_not_initialized",
            "tool": name,
        }
    )


def _unknown_tool_response(name: str) -> list[TextContent]:
    return text_response(
        {
            "status": "error",
            "error": "unknown_tool",
            "tool": name,
        }
    )


async def _dispatch_tool(
    ctx: object,
    name: str,
    arguments: dict,
    *,
    service_resolver: ToolServiceResolver,
    record_evidence: bool = False,
    compact_success: bool = False,
) -> list[TextContent]:
    if not isinstance(ctx, ApplicationContext):
        return _runtime_not_initialized_response(name)

    service = service_resolver().get(name)
    if service is None:
        return _unknown_tool_response(name)

    evidence: DirectMutationEvidence | None = None
    if record_evidence and getattr(ctx, "direct_mutation_evidence", None) is not None:
        evidence = DirectMutationEvidence.start(
            task_id=None,
            execution_epoch=None,
            session_id=getattr(ctx, "session_id", None),
            call_id=None,
            sequence=None,
            tool_name=name,
            arguments=arguments,
        ).finish(
            payload={"before_entities": _before_entity_snapshots(ctx, arguments)},
            ledger_entry={},
        )
    response: list[TextContent] | None = None
    try:
        response = await call_service(service, ctx, arguments, compact_success=compact_success)
        return response
    finally:
        if evidence is not None:
            _finalize_direct_mutation_evidence(ctx, evidence, arguments, response)


def tool_services() -> dict[str, ToolService]:
    from mcp_memory.mcp.services import (
        read_memory_records_service,
        record_thought_service,
        search_memory_records_async_service,
    )

    return {
        "record_thought": record_thought_service,
        "search_memory_records": search_memory_records_async_service,
        "read_memory_records": read_memory_records_service,
    }


def internal_tool_services() -> dict[str, ToolService]:
    from mcp_memory.mcp.internal_mutation_services import (
        internal_archive_memory_record_service,
        internal_update_memory_record_service,
    )

    return {
        "internal_update_memory_record": internal_update_memory_record_service,
        "internal_archive_memory_record": internal_archive_memory_record_service,
    }


async def dispatch_memory_tool(
    ctx: object,
    name: str,
    arguments: dict,
) -> list[TextContent]:
    if name == "update_memory_record":
        return await _dispatch_public_memory_update(ctx, arguments)
    return await _dispatch_tool(
        ctx,
        name,
        arguments,
        service_resolver=tool_services,
        compact_success=True,
    )


async def _dispatch_public_memory_update(ctx: object, arguments: dict) -> list[TextContent]:
    from mcp_memory.mcp.adapters import parse_update_memory_record_arguments
    from mcp_memory.mcp.services import resolve_public_memory_ref

    if not isinstance(ctx, ApplicationContext):
        return _runtime_not_initialized_response("update_memory_record")
    try:
        request = parse_update_memory_record_arguments(arguments)
    except (TypeError, ValueError) as exc:
        return text_response({"status": "error", "error": "invalid_arguments", "detail": str(exc)})
    memory_id = resolve_public_memory_ref(ctx, request.pop("memory_ref"))
    if memory_id is None:
        return text_response({"status": "error", "error": "memory_not_found"})
    # Status-only requests retire the record without the write-quality guardrails,
    # which would otherwise reject archiving a legacy record with a weak title.
    if set(request) == {"status"}:
        return await dispatch_internal_memory_tool(ctx, "internal_archive_memory_record", {"memory_id": memory_id})
    return await dispatch_internal_memory_tool(
        ctx,
        "internal_update_memory_record",
        {"memory_id": memory_id, **request},
    )


async def dispatch_internal_memory_tool(
    ctx: object,
    name: str,
    arguments: dict,
) -> list[TextContent]:
    return await _dispatch_tool(
        ctx,
        name,
        arguments,
        service_resolver=internal_tool_services,
        record_evidence=True,
    )


def _finalize_direct_mutation_evidence(
    ctx: ApplicationContext,
    evidence: DirectMutationEvidence,
    arguments: dict[str, object],
    response: object,
) -> None:
    payload = _response_payload(response)
    before_entities = evidence.payload.get("before_entities")
    deltas = entity_deltas_for_payload(
        payload,
        arguments,
        repository=getattr(ctx, "repository", None),
        before_entities=before_entities if isinstance(before_entities, dict) else None,
    )
    semantic = _semantic_postcondition(ctx, payload, deltas)
    finalized = reconcile_direct_mutation_evidence(
        evidence.finish(payload=payload, ledger_entry={}, deltas=deltas),
        ledger_entry={},
        payload=payload,
        semantic_postcondition=semantic,
    )
    store = getattr(ctx, "direct_mutation_evidence", None)
    saver = getattr(store, "save", None)
    if callable(saver):
        saver(finalized)


def _response_payload(response: object) -> dict[str, object]:
    if not isinstance(response, list):
        return {"status": "error", "error": "missing_response"}
    for content in response:
        if content.type == "text":
            try:
                value = json.loads(content.text)
            except (TypeError, ValueError):
                return {"status": "error", "error": "malformed_response"}
            return value if isinstance(value, dict) else {"status": "error", "error": "malformed_response"}
    return {"status": "error", "error": "missing_response"}


def _semantic_postcondition(
    ctx: ApplicationContext,
    payload: dict[str, object],
    deltas: tuple[object, ...],
) -> bool | None:
    if payload.get("status", "ok") == "error":
        return False
    if not deltas:
        return False
    repository = getattr(ctx, "repository", None)
    return True if repository is not None else None


def _before_entity_snapshots(ctx: ApplicationContext, arguments: dict[str, object]) -> dict[str, dict[str, object]]:
    repository = getattr(ctx, "repository", None)
    getter = getattr(repository, "get_memory", None)
    if not callable(getter):
        return {}
    values: dict[str, dict[str, object]] = {}
    for key in ("memory_id", "source_memory_id", "canonical_memory_id", "source_id", "target_id"):
        value = arguments.get(key)
        if not isinstance(value, str) or value.startswith("ext:"):
            continue
        record = getter(value)
        if record is not None:
            values[value] = {"id": value, "updated_at": getattr(record, "updated_at", None), "status": getattr(record, "status", None)}
    return values
