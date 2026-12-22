from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from mcp_memory.config import Config
from mcp_memory.core.ports.providers import ProviderPolicyEventPort
from mcp_memory.core.ports.tasks import TaskRecord
from mcp_memory.core.provider_admission import ProviderAdmissionDecision
from mcp_memory.core.task_policy import is_deterministic_task

logger = logging.getLogger(__name__)
_PROVIDER_WARNING_MIN_INTERVAL_SECONDS = 600.0
_provider_warning_state: dict[tuple[str, str | None, tuple[str, ...], str | None], float] = {}


@dataclass(frozen=True)
class ProviderSelectionInputs:
    config: Config | None = None
    ai_provider_registry: Mapping[str, Mapping[str, object]] | None = None
    provider_policy_events: ProviderPolicyEventPort | None = None


@dataclass(frozen=True)
class ProviderSelectionRequest:
    task_name: str
    task_id: str | None = None
    execution_epoch: int | None = None
    workspace_id: str | None = None


def select_provider_for_request(
    inputs: ProviderSelectionInputs,
    provider: Any,
    request: ProviderSelectionRequest,
    *,
    record_admission_skips: bool = True,
):
    task_name = request.task_name
    if is_deterministic_task(inputs.config, task_name):
        return None

    registry = inputs.ai_provider_registry or {}
    routing = None if inputs.config is None else inputs.config.provider_routing
    candidate_route_keys = _candidate_route_keys_for_task(
        routing=routing,
        task_name=task_name,
    )

    if candidate_route_keys:
        logger.debug(
            "Provider routing attempting configured routes",
            extra={"task_name": task_name, "candidate_routes": candidate_route_keys},
        )
        found_routed_provider = False
        for route_key in candidate_route_keys:
            bundle = registry.get(route_key)
            if not isinstance(bundle, dict):
                continue
            selected_provider = bundle.get("json")
            if selected_provider is None:
                continue
            found_routed_provider = True
            bound_provider = bind_provider_context(selected_provider, request=request)
            bound_provider = bind_route_context(
                bound_provider,
                provider_profile=route_key,
                route_available=_has_later_route(
                    candidate_route_keys,
                    route_key,
                    registry=registry,
                ),
            )
            admission = _provider_admission_decision(selected_provider)
            if not admission.allowed:
                if record_admission_skips:
                    _record_admission_skip(bound_provider, admission)
                _record_provider_policy_event(
                    inputs,
                    request=request,
                    event_kind="route_skipped",
                    provider=selected_provider,
                    route_key=route_key,
                    candidate_routes=candidate_route_keys,
                    reason=admission,
                )
                logger.debug(
                    "Provider route skipped because admission control denied availability",
                    extra={
                        "task_name": task_name,
                        "route_key": route_key,
                        "reason": admission.reason,
                        "retry_delay_seconds": admission.retry_delay_seconds,
                    },
                )
                continue
            return bound_provider
        if found_routed_provider:
            warning_suppressed = _log_provider_warning_once(
                "Provider routing exhausted all configured routes",
                warning_kind="routes_exhausted",
                task_name=task_name,
                route_keys=candidate_route_keys,
            )
            _record_provider_policy_event(
                inputs,
                request=request,
                event_kind="route_exhausted",
                warning_kind="routes_exhausted",
                candidate_routes=candidate_route_keys,
                warning_suppressed=warning_suppressed,
            )
            return None

    selected_provider = provider
    if selected_provider is None:
        logger.warning(
            "No provider available for task after routing and legacy fallback",
            extra={"task_name": task_name},
        )
        return None
    admission = _provider_admission_decision(selected_provider)
    if not admission.allowed:
        if record_admission_skips:
            _record_admission_skip(bind_provider_context(selected_provider, request=request), admission)
        warning_suppressed = _log_provider_warning_once(
            "Legacy fallback provider is unavailable due to admission control",
            warning_kind="legacy_fallback_denied",
            task_name=task_name,
            route_keys=(),
            reason=admission.reason,
        )
        _record_provider_policy_event(
            inputs,
            request=request,
            event_kind="legacy_fallback_denied",
            warning_kind="legacy_fallback_denied",
            provider=selected_provider,
            reason=admission,
            warning_suppressed=warning_suppressed,
        )
        return None
    return bind_route_context(
        bind_provider_context(selected_provider, request=request),
        provider_profile=getattr(selected_provider, "_provider_key", "legacy"),
        route_available=False,
    )


def select_provider_for_inputs(
    inputs: ProviderSelectionInputs,
    provider: Any,
    task_name: str,
    task: TaskRecord,
):
    return select_provider_for_request(
        inputs,
        provider,
        ProviderSelectionRequest(
            task_name=task_name,
            task_id=task.id,
            execution_epoch=task.execution_epoch,
            workspace_id=task.workspace_id,
        ),
    )


def _budget_available(provider: Any) -> bool:
    budget_available = getattr(provider, "budget_available", None)
    if not callable(budget_available):
        return True
    return bool(budget_available())


def _provider_admission_decision(provider: Any) -> ProviderAdmissionDecision:
    admission_decision = getattr(provider, "admission_decision", None)
    if callable(admission_decision):
        decision = admission_decision()
        if isinstance(decision, ProviderAdmissionDecision):
            return decision
    return ProviderAdmissionDecision(allowed=_budget_available(provider))


def _record_admission_skip(provider: Any, admission: ProviderAdmissionDecision) -> None:
    recorder = getattr(provider, "record_admission_skip", None)
    if callable(recorder):
        recorder(admission)


def bind_provider_context(selected_provider: Any, *, request: ProviderSelectionRequest):
    binder = getattr(selected_provider, "with_usage_context", None)
    if not callable(binder):
        return selected_provider
    return binder(
        task_name=request.task_name,
        task_id=request.task_id,
        execution_epoch=request.execution_epoch,
        workspace_id=request.workspace_id,
    )


def bind_route_context(
    selected_provider: Any,
    *,
    provider_profile: str,
    route_available: bool,
):
    binder = getattr(selected_provider, "with_route_context", None)
    if not callable(binder):
        return selected_provider
    return binder(
        provider_profile=provider_profile,
        route_available=route_available,
    )


def _has_later_route(
    candidate_route_keys: list[str],
    route_key: str,
    *,
    registry: Mapping[str, Mapping[str, object]],
) -> bool:
    try:
        index = candidate_route_keys.index(route_key)
    except ValueError:
        return False
    return any(
        registry.get(key, {}).get("json") is not None
        for key in candidate_route_keys[index + 1 :]
    )


def _candidate_route_keys_for_task(*, routing, task_name: str) -> list[str]:
    if routing is None:
        return []
    if task_name in routing.task_routes:
        return routing.task_routes[task_name]
    return routing.default_json_route


def _record_provider_policy_event(
    inputs: ProviderSelectionInputs,
    *,
    request: ProviderSelectionRequest,
    event_kind: str,
    warning_kind: str | None = None,
    provider: Any = None,
    route_key: str | None = None,
    candidate_routes: list[str] | tuple[str, ...] = (),
    reason: ProviderAdmissionDecision | None = None,
    warning_suppressed: bool = False,
) -> None:
    repository = inputs.provider_policy_events
    if repository is None:
        return
    repository.record_event(
        task_name=request.task_name,
        task_id=request.task_id,
        event_kind=event_kind,
        warning_kind=warning_kind,
        provider_key=getattr(provider, "_provider_key", None),
        provider_name=getattr(provider, "_provider_name", None),
        model_name=getattr(provider, "_model_name", None),
        route_key=route_key,
        candidate_routes=list(candidate_routes),
        reason_category=None if reason is None else reason.reason_category,
        reason_code=None if reason is None else reason.reason,
        retry_delay_seconds=None if reason is None else reason.retry_delay_seconds,
        warning_suppressed=warning_suppressed,
    )


def _log_provider_warning_once(
    message: str,
    *,
    warning_kind: str,
    task_name: str,
    route_keys: list[str] | tuple[str, ...],
    reason: str | None = None,
    now: float | None = None,
 ) -> bool:
    current_time = time.time() if now is None else now
    key = (warning_kind, task_name, tuple(route_keys), reason)
    previous_logged_at = _provider_warning_state.get(key)
    if (
        previous_logged_at is not None
        and current_time - previous_logged_at < _PROVIDER_WARNING_MIN_INTERVAL_SECONDS
    ):
        return True
    _provider_warning_state[key] = current_time
    extra = {
        "task_name": task_name,
        "candidate_routes": list(route_keys),
    }
    if reason is not None:
        extra["reason"] = reason
    logger.warning(message, extra=extra)
    return False
