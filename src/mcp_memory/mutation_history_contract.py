"""Contract constants, errors, and identity checks shared by SQLite and Postgres mutation history."""

from __future__ import annotations

from typing import Any

from mcp_memory.mutation_history import (
    MutationEvent,
    RestoreRequest,
)

MAX_HISTORY_READ_LIMIT = 1000


class MutationHistoryIdentityConflictError(ValueError):
    """Raised when an idempotency key is reused for a different request."""


class MutationHistoryTerminalizationError(ValueError):
    """Raised when a terminal result conflicts with the first terminal result."""


def event_identity_matches(left: MutationEvent, right: MutationEvent, *, include_id: bool) -> bool:
    left_data = left.model_dump(mode="json")
    right_data = right.model_dump(mode="json")
    for key in ("created_at", "terminalized_at"):
        left_data.pop(key, None)
        right_data.pop(key, None)
    if not include_id:
        left_data.pop("id", None)
        right_data.pop("id", None)
    return left_data == right_data


def restore_request_identity_matches(
    request: RestoreRequest,
    *,
    target_event_id: str,
    scope: str,
    expected_record_tokens: Any,
    expected_link_tokens: Any,
    actor_id: object,
    reason: str,
    confirmation: bool,
) -> bool:
    return (
        target_event_id == str(request.target_event_id)
        and scope == str(request.scope)
        and expected_record_tokens == {str(key): value for key, value in request.expected_record_tokens.items()}
        and expected_link_tokens == request.expected_link_tokens
        and actor_id == request.actor_id
        and reason == request.reason
        and confirmation == request.confirmation
    )
