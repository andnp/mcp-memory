from __future__ import annotations

import asyncio
import copy
import json
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from mcp_memory.core.ports.search import INTERNAL_SEARCH_TOOL_NAME
from mcp_memory.core.providers._json_cli import (
    PROVIDER_SUBPROCESS_HEARTBEAT_SECONDS,
    AIResponse,
    build_cli_failure_exception,
    chain_observers,
)
from mcp_memory.core.providers.interfaces import (
    AgenticRunResult,
    AgenticSession,
    ProviderAttemptFinishedEvent,
    ProviderAttemptHeartbeatEvent,
    ProviderAttemptStartedEvent,
    ProviderObserver,
    ProviderObserverEvent,
    ProviderTokenUsage,
)

logger = logging.getLogger(__name__)

# Module-level cache for lazy imports (allows tests to patch these)
_imported_modules = None
CopilotClient = None
PermissionHandler = None
PermissionDecisionReject = None
ToolSet = None
AssistantMessageData = None
AssistantUsageData = None
SessionErrorData = None


def _import_copilot_modules():
    """Lazily import copilot modules to allow daemon startup without the package."""
    global _imported_modules, CopilotClient, PermissionHandler, PermissionDecisionReject, ToolSet, AssistantMessageData, AssistantUsageData, SessionErrorData

    # Return cached versions if already imported
    if _imported_modules is not None:
        return _imported_modules

    try:
        from copilot import CopilotClient as _CopilotClient
        from copilot import ToolSet as _ToolSet
        from copilot.rpc import PermissionDecisionReject as _PermissionDecisionReject
        from copilot.session import PermissionHandler as _PermissionHandler
        from copilot.session_events import AssistantMessageData as _AssistantMessageData
        from copilot.session_events import AssistantUsageData as _AssistantUsageData
        from copilot.session_events import SessionErrorData as _SessionErrorData

        # Cache and set module-level attributes for test patching
        _imported_modules = (
            _CopilotClient,
            _PermissionHandler,
            _AssistantMessageData,
            _AssistantUsageData,
            _SessionErrorData,
        )
        CopilotClient = _CopilotClient
        PermissionHandler = _PermissionHandler
        PermissionDecisionReject = _PermissionDecisionReject
        ToolSet = _ToolSet
        AssistantMessageData = _AssistantMessageData
        AssistantUsageData = _AssistantUsageData
        SessionErrorData = _SessionErrorData

        return _imported_modules
    except ImportError as exc:
        raise ImportError(
            "The 'github-copilot-sdk' package is required to use the Copilot SDK provider. "
            "Install it with: pip install github-copilot-sdk"
        ) from exc


# Try to import on module load so tests can patch the modules
try:
    _import_copilot_modules()
except ImportError:
    # It's okay if copilot is not installed - it will be lazily imported on first use
    pass


@dataclass(frozen=True, slots=True)
class _CopilotSessionResult:
    event: Any
    token_usage: ProviderTokenUsage | None


@dataclass(slots=True)
class _CopilotTokenUsageAccumulator:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    observed_usage_event: bool = False

    def observe(self, event: Any) -> None:
        usage_type = globals()["AssistantUsageData"]
        if usage_type is None or not isinstance(getattr(event, "data", None), usage_type):
            return
        data = event.data
        self.observed_usage_event = True
        self.input_tokens = _sum_optional(self.input_tokens, _optional_token_value(data.input_tokens))
        self.output_tokens = _sum_optional(self.output_tokens, _optional_token_value(data.output_tokens))
        self.cached_input_tokens = _sum_optional(
            self.cached_input_tokens,
            _optional_token_value(data.cache_read_tokens),
        )
        self.cache_write_tokens = _sum_optional(
            self.cache_write_tokens,
            _optional_token_value(data.cache_write_tokens),
        )
        self.reasoning_tokens = _sum_optional(
            self.reasoning_tokens,
            _optional_token_value(data.reasoning_tokens),
        )

    def finish(self, event: Any) -> ProviderTokenUsage | None:
        if not self.observed_usage_event:
            message_data = getattr(event, "data", None)
            message_type = globals()["AssistantMessageData"]
            if message_type is not None and isinstance(message_data, message_type):
                self.output_tokens = _optional_token_value(getattr(message_data, "output_tokens", None))
        if not any(
            value is not None
            for value in (
                self.input_tokens,
                self.output_tokens,
                self.cached_input_tokens,
                self.cache_write_tokens,
                self.reasoning_tokens,
                self.total_tokens,
            )
        ):
            return None
        total_tokens = self.total_tokens
        if total_tokens is None and self.input_tokens is not None and self.output_tokens is not None:
            total_tokens = self.input_tokens + self.output_tokens
        return ProviderTokenUsage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cached_input_tokens=self.cached_input_tokens,
            cache_write_tokens=self.cache_write_tokens,
            reasoning_tokens=self.reasoning_tokens,
            total_tokens=total_tokens,
            source=(
                "copilot_sdk_assistant_usage"
                if self.observed_usage_event
                else "copilot_sdk_assistant_message"
            ),
        )


def _optional_token_value(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return max(int(cast(Any, value)), 0)
    except (TypeError, ValueError):
        return None


def _sum_optional(left: int | None, right: int | None) -> int | None:
    if left is None:
        return right
    if right is None:
        return left
    return left + right


def _subscribe_to_token_usage(session: Any, accumulator: _CopilotTokenUsageAccumulator):
    on = getattr(session, "on", None)
    if not callable(on):
        return lambda: None
    try:
        unsubscribe = on(accumulator.observe)
    except Exception:
        logger.debug("Copilot session does not support usage subscriptions", exc_info=True)
        return lambda: None
    return unsubscribe if callable(unsubscribe) else (lambda: None)


def _reject_permission(request: object, invocation: dict[str, str]):
    return globals()["PermissionDecisionReject"]()


class CopilotSDKProvider:
    provider_name = "Copilot SDK"

    def __init__(
        self,
        *,
        model: str = "gpt-6-luna",
        reasoning_effort: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
        cwd: str | None = None,
        observer: ProviderObserver | None = None,
    ) -> None:
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._cwd = cwd
        self._observer = observer

    def with_observer(self, observer: ProviderObserver):
        clone = copy.copy(self)
        existing = getattr(self, "_observer", None)
        if existing is None:
            clone._observer = observer
        else:
            clone._observer = chain_observers(existing, observer)
        return clone

    async def ask_json(self, prompt: str) -> dict[str, Any]:
        last_error: str | None = None
        options: dict[str, object] = {"on_permission_request": _reject_permission, "available_tools": []}
        for attempt in range(self._max_retries + 1):
            response = await self._execute(prompt, attempt=attempt + 1, session_options=options)
            if response.success:
                assert response.parsed is not None
                return response.parsed
            last_error = response.error
            if attempt < self._max_retries:
                logger.warning(
                    "%s attempt %d failed: %s. Retrying...",
                    self.provider_name,
                    attempt + 1,
                    last_error,
                )
        raise build_cli_failure_exception(self.provider_name, self._max_retries + 1, last_error)

    async def ask(self, prompt: str) -> dict[str, Any]:
        return await self.ask_json(prompt)

    async def _execute(self, prompt: str, *, attempt: int, session_options: Mapping[str, object]) -> AIResponse:
        started_at = time.time()
        self._notify(ProviderAttemptStartedEvent(attempt=attempt, prompt=prompt, subprocess_pid=None, started_at=started_at))
        try:
            session_result = await self._send_with_heartbeat(
                prompt, started_at=started_at, attempt=attempt, session_options=session_options
            )
        except TimeoutError:
            response = AIResponse(raw_text="", parsed=None, error="Command timed out")
            self._finish(attempt=attempt, prompt=prompt, started_at=started_at, status="timeout", response=response)
            return response
        except Exception as exc:
            response = AIResponse(
                raw_text="",
                parsed=None,
                error=str(exc),
                token_usage=getattr(exc, "copilot_token_usage", None),
            )
            self._finish(attempt=attempt, prompt=prompt, started_at=started_at, status="error", response=response)
            return response

        response = _to_ai_response(session_result.event, token_usage=session_result.token_usage)
        self._finish(
            attempt=attempt,
            prompt=prompt,
            started_at=started_at,
            status="success" if response.success else ("error" if response.error and "did not contain" not in response.error else "parse_error"),
            response=response,
        )
        return response

    async def _send_with_heartbeat(
        self,
        prompt: str,
        *,
        started_at: float,
        attempt: int,
        session_options: Mapping[str, object],
    ) -> _CopilotSessionResult:
        # Use global CopilotClient (may be patched in tests)
        if globals()['CopilotClient'] is None:
            _import_copilot_modules()
        _CopilotClient = globals()['CopilotClient']
        operation_task = asyncio.ensure_future(
            self._run_session(prompt, client_factory=_CopilotClient, session_options=session_options)
        )
        deadline = time.monotonic() + self._timeout_seconds
        try:
            while True:
                remaining_seconds = deadline - time.monotonic()
                if remaining_seconds <= 0:
                    raise TimeoutError
                try:
                    return await asyncio.wait_for(
                        asyncio.shield(operation_task),
                        timeout=min(PROVIDER_SUBPROCESS_HEARTBEAT_SECONDS, remaining_seconds),
                    )
                except TimeoutError:
                    if operation_task.done():
                        return operation_task.result()
                    heartbeat_at = time.time()
                    self._notify(
                        ProviderAttemptHeartbeatEvent(
                            attempt=attempt,
                            prompt=prompt,
                            subprocess_pid=None,
                            started_at=started_at,
                            heartbeat_at=heartbeat_at,
                            elapsed_seconds=max(heartbeat_at - started_at, 0.0),
                        )
                    )
        finally:
            if not operation_task.done():
                operation_task.cancel()
                try:
                    await operation_task
                except asyncio.CancelledError:
                    pass

    async def _run_session(self, prompt: str, *, client_factory, session_options: Mapping[str, object]):
        async with client_factory(working_directory=self._cwd) as client:
            session = await client.create_session(
                model=self._model,
                reasoning_effort=self._reasoning_effort,
                skip_custom_instructions=True,
                **session_options,
            )
            usage = _CopilotTokenUsageAccumulator()
            unsubscribe = _subscribe_to_token_usage(session, usage)
            try:
                event = await session.send_and_wait(prompt, timeout=self._timeout_seconds)
                return _CopilotSessionResult(event=event, token_usage=usage.finish(event))
            except BaseException as exc:
                token_usage = usage.finish(None)
                if token_usage is not None:
                    setattr(exc, "copilot_token_usage", token_usage)
                raise
            finally:
                unsubscribe()
                await session.disconnect()

    def _finish(self, *, attempt: int, prompt: str, started_at: float, status: str, response: AIResponse) -> None:
        completed_at = time.time()
        self._notify(
            ProviderAttemptFinishedEvent(
                attempt=attempt,
                prompt=prompt,
                subprocess_pid=None,
                started_at=started_at,
                completed_at=completed_at,
                duration_seconds=max(completed_at - started_at, 0.0),
                status=status,
                returncode=None,
                raw_text=response.raw_text,
                parsed=response.parsed,
                error_text=response.error,
                token_usage=response.token_usage,
            )
        )

    def _notify(self, payload: ProviderObserverEvent) -> None:
        observer = getattr(self, "_observer", None)
        if observer is None:
            return
        try:
            observer(payload)
        except Exception:
            logger.exception("Provider observer failed")


class CopilotSDKAgenticProvider(CopilotSDKProvider):
    provider_name = "Copilot SDK Agentic"
    _DEFAULT_INTERNAL_TOOL_NAMES = (
        "task_complete",
        "internal_task_complete",
        INTERNAL_SEARCH_TOOL_NAME,
        "internal_read_memory_record",
        "internal_list_memory_records",
        "internal_get_next_curator_batch",
        "internal_get_compatible_work_batch",
        "internal_get_next_ingest_batch",
        "internal_heartbeat_work_item",
        "internal_complete_work_item",
        "internal_defer_work_item",
        "internal_release_work_item",
        "internal_ingest_append_memory",
        "internal_ingest_create_memory",
        "internal_append_memory_content",
        "internal_archive_memory_record",
        "internal_merge_memory_into_canonical",
        "internal_split_memory_record",
        "internal_create_memory_record",
        "internal_update_memory_record",
        "internal_delete_memory_record",
        "internal_create_memory_link",
        "internal_delete_memory_link",
    )

    def __init__(
        self,
        *,
        model: str = "gpt-6-luna",
        reasoning_effort: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
        cwd: str | None = None,
        observer: ProviderObserver | None = None,
        internal_server_name: str = "mcp-memory-internal",
        allowed_tool_names: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(
            model=model,
            reasoning_effort=reasoning_effort,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            cwd=cwd,
            observer=observer,
        )
        self._internal_server_name = internal_server_name
        self._allowed_tool_names = tuple(allowed_tool_names or self._DEFAULT_INTERNAL_TOOL_NAMES)

    def with_allowed_tool_names(self, allowed_tool_names: tuple[str, ...]):
        clone = copy.copy(self)
        clone._allowed_tool_names = tuple(dict.fromkeys(allowed_tool_names))
        return clone

    def _mcp_servers(self) -> dict[str, Any]:
        workspace_root = self._cwd or str(Path.cwd())
        return {
            self._internal_server_name: {
                "type": "stdio",
                "command": "uv",
                "args": ["run", "mcp-memory", "internal-run", "--workspace-root", workspace_root],
                "cwd": workspace_root,
                "tools": list(self._allowed_tool_names),
                "timeout": int(max(self._timeout_seconds, 1.0) * 1000),
            }
        }

    async def _send_session_with_heartbeat(
        self,
        session: Any,
        prompt: str,
        *,
        allow_non_json: bool = False,
    ) -> AIResponse:
        started_at = time.time()
        self._notify(
            ProviderAttemptStartedEvent(
                attempt=1,
                prompt=prompt,
                subprocess_pid=None,
                started_at=started_at,
            )
        )
        usage = _CopilotTokenUsageAccumulator()
        unsubscribe = _subscribe_to_token_usage(session, usage)
        operation_task = asyncio.ensure_future(
            session.send_and_wait(prompt, timeout=self._timeout_seconds)
        )
        deadline = time.monotonic() + self._timeout_seconds
        try:
            while True:
                remaining_seconds = deadline - time.monotonic()
                if remaining_seconds <= 0:
                    raise TimeoutError
                try:
                    event = await asyncio.wait_for(
                        asyncio.shield(operation_task),
                        timeout=min(PROVIDER_SUBPROCESS_HEARTBEAT_SECONDS, remaining_seconds),
                    )
                    response = _to_ai_response(
                        event,
                        allow_non_json=allow_non_json,
                        token_usage=usage.finish(event),
                    )
                    self._finish(
                        attempt=1,
                        prompt=prompt,
                        started_at=started_at,
                        status="success" if response.success else "error",
                        response=response,
                    )
                    return response
                except TimeoutError:
                    if operation_task.done():
                        response = _to_ai_response(
                            operation_task.result(),
                            allow_non_json=allow_non_json,
                            token_usage=usage.finish(operation_task.result()),
                        )
                        self._finish(
                            attempt=1,
                            prompt=prompt,
                            started_at=started_at,
                            status="success" if response.success else "error",
                            response=response,
                        )
                        return response
                    heartbeat_at = time.time()
                    self._notify(
                        ProviderAttemptHeartbeatEvent(
                            attempt=1,
                            prompt=prompt,
                            subprocess_pid=None,
                            started_at=started_at,
                            heartbeat_at=heartbeat_at,
                            elapsed_seconds=max(heartbeat_at - started_at, 0.0),
                        )
                    )
        finally:
            unsubscribe()
            if not operation_task.done():
                operation_task.cancel()
                try:
                    await operation_task
                except asyncio.CancelledError:
                    pass

    async def run_agent(self, prompt: str) -> AgenticRunResult:
        last_response: AIResponse | None = None
        options: dict[str, object] = {
            "on_permission_request": globals()["PermissionHandler"].approve_all,
            "mcp_servers": self._mcp_servers(),
            "available_tools": globals()["ToolSet"]().add_mcp("*").add_custom("*"),
        }
        for attempt in range(self._max_retries + 1):
            response = await self._execute(prompt, attempt=attempt + 1, session_options=options)
            last_response = response
            if response.success:
                return AgenticRunResult(
                    status="success",
                    summary=_extract_summary(response.parsed),
                    raw_text=response.raw_text,
                    parsed=response.parsed,
                    subprocess_pid=None,
                    token_usage=response.token_usage,
                )
        assert last_response is not None
        raise build_cli_failure_exception(self.provider_name, self._max_retries + 1, last_response.error)

    async def open_agent_session(
        self,
        *,
        allowed_tool_names: tuple[str, ...] | None = None,
        tools: list[Any] | None = None,
    ) -> AgenticSession:
        if globals()["CopilotClient"] is None:
            _import_copilot_modules()
        client = globals()["CopilotClient"](working_directory=self._cwd)
        await client.__aenter__()
        try:
            session = await client.create_session(
                model=self._model,
                reasoning_effort=self._reasoning_effort,
                on_permission_request=globals()["PermissionHandler"].approve_all,
                tools=tools,
                mcp_servers=self._mcp_servers()
                if allowed_tool_names is None
                else self.with_allowed_tool_names(allowed_tool_names)._mcp_servers(),
                available_tools=globals()["ToolSet"]().add_mcp("*").add_custom("*"),
                skip_custom_instructions=True,
            )
        except BaseException:
            await client.__aexit__(None, None, None)
            raise
        return _CopilotSDKAgenticSession(self, client, session, allow_non_json=bool(tools))


class _CopilotSDKAgenticSession:
    def __init__(
        self,
        provider: CopilotSDKAgenticProvider,
        client: Any,
        session: Any,
        *,
        allow_non_json: bool,
    ) -> None:
        self._provider = provider
        self._client = client
        self._session = session
        self._allow_non_json = allow_non_json
        self._closed = False

    async def run_agent(self, prompt: str) -> AgenticRunResult:
        if self._closed:
            raise RuntimeError("agentic_session_closed")
        response = await self._provider._send_session_with_heartbeat(
            self._session,
            prompt,
            allow_non_json=self._allow_non_json,
        )
        if not response.success:
            raise build_cli_failure_exception(
                self._provider.provider_name,
                1,
                response.error,
            )
        return AgenticRunResult(
            status="success",
            summary=_extract_summary(response.parsed),
            raw_text=response.raw_text,
            parsed=response.parsed,
            subprocess_pid=None,
            token_usage=response.token_usage,
        )

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self._session.disconnect()
        finally:
            await self._client.__aexit__(None, None, None)


def _to_ai_response(
    event: Any,
    *,
    allow_non_json: bool = False,
    token_usage: ProviderTokenUsage | None = None,
) -> AIResponse:
    # Use global modules (may be patched in tests)
    if globals()['AssistantMessageData'] is None:
        _import_copilot_modules()
    _AssistantMessageData = globals()['AssistantMessageData']
    _SessionErrorData = globals()['SessionErrorData']

    if event is None:
        return AIResponse(raw_text="", parsed=None, error="No assistant message received", token_usage=token_usage)
    if isinstance(event.data, _SessionErrorData):
        return AIResponse(
            raw_text="",
            parsed=None,
            error=f"{event.data.error_type}: {event.data.message}",
            token_usage=token_usage,
        )
    if not isinstance(event.data, _AssistantMessageData):
        return AIResponse(
            raw_text="",
            parsed=None,
            error="No assistant message content found",
            token_usage=token_usage,
        )
    content = event.data.content
    parsed = _extract_json_object(content)
    if parsed is None:
        if allow_non_json:
            return AIResponse(raw_text=content, parsed={}, token_usage=token_usage)
        return AIResponse(
            raw_text=content,
            parsed=None,
            error="Assistant message did not contain a JSON object",
            token_usage=token_usage,
        )
    return AIResponse(raw_text=content, parsed=parsed, token_usage=token_usage)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        json_start = text.find("{")
        json_end = text.rfind("}") + 1
        if json_start < 0 or json_end <= json_start:
            return None
        try:
            parsed = json.loads(text[json_start:json_end])
        except json.JSONDecodeError:
            return None
    if isinstance(parsed, dict):
        return parsed
    return None


def _extract_summary(parsed: dict[str, Any] | None) -> str | None:
    if not isinstance(parsed, dict):
        return None
    for key in ("summary", "result", "response"):
        value = parsed.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None
