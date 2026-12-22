"""Pure domain contracts for mutation history, protection, and restore."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from mcp_memory.core.curation_identity import record_snapshot, record_token


class MutationHistoryModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MutationActorKind(StrEnum):
    USER = "user"
    MAINTENANCE = "maintenance"
    SYSTEM = "system"
    RESTORE = "restore"


class MutationEventStatus(StrEnum):
    APPLIED = "applied"
    REJECTED = "rejected"
    STALE = "stale"
    FAILED = "failed"


class RevisionRole(StrEnum):
    TARGET = "target"
    CANONICAL = "canonical"
    SOURCE = "source"
    ORIGINAL = "original"
    SPLIT_CHILD = "split_child"


class ProtectionMode(StrEnum):
    NO_AUTONOMOUS_MUTATION = "no_autonomous_mutation"
    NO_AUTONOMOUS_DESTRUCTIVE_CHANGE = "no_autonomous_destructive_change"
    MANUAL_REVIEW_REQUIRED = "manual_review_required"
    LOCAL_PROVIDER_ONLY = "local_provider_only"
    NO_EXTERNAL_PROVIDER_DISCLOSURE = "no_external_provider_disclosure"
    PINNED_ACTIVE = "pinned_active"


class RestoreScope(StrEnum):
    ALL = "all"
    RECORDS = "records"
    LINKS = "links"


class RestoreResultStatus(StrEnum):
    APPLIED = "applied"
    CONFLICT = "conflict"
    REJECTED = "rejected"
    ALREADY_APPLIED = "already_applied"
    FAILED = "failed"


class MutationEvent(MutationHistoryModel):
    id: UUID
    operation: str
    actor_kind: MutationActorKind
    actor_id: str | None = None
    family: str | None = None
    task_id: UUID | None = None
    curation_run_id: UUID | None = None
    plan_id: UUID | None = None
    action_id: UUID | None = None
    provider_id: str | None = None
    reason_code: str | None = None
    rationale: str | None = None
    policy_version: str | None = None
    schema_version: int = 1
    status: MutationEventStatus
    restores_event_id: UUID | None = None
    idempotency_key: str | None = None
    created_at: datetime | None = None
    terminalized_at: datetime | None = None


class RecordRevision(MutationHistoryModel):
    event_id: UUID
    memory_id: UUID
    role: RevisionRole
    before_exists: bool
    before_snapshot: dict[str, Any] | None = None
    after_exists: bool
    after_snapshot: dict[str, Any] | None = None
    before_token: str | None = None
    after_token: str | None = None


class LinkRevision(MutationHistoryModel):
    event_id: UUID
    source_id: UUID
    target_id: UUID
    link_type: str
    context: str | None = None
    before_exists: bool
    after_exists: bool


class Protection(MutationHistoryModel):
    memory_id: UUID
    mode: ProtectionMode
    reason: str
    actor_id: str | None = None
    created_at: datetime | None = None
    expires_at: datetime | None = None


def is_protection_active(
    expires_at: object,
    *,
    now: datetime | None = None,
) -> bool:
    """Return whether a protection is active at one UTC instant.

    Expiry is strict: a protection whose expiry equals ``now`` is expired.
    Naive timestamps are interpreted as UTC for compatibility with older
    records, while malformed timestamps fail closed as active protections.
    """
    if expires_at is None:
        return True
    try:
        if isinstance(expires_at, str):
            expiry = datetime.fromisoformat(expires_at)
        elif isinstance(expires_at, datetime):
            expiry = expires_at
        else:
            return True
    except ValueError:
        return True
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=UTC)
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    return expiry > current


class RestoreRequest(MutationHistoryModel):
    target_event_id: UUID
    scope: RestoreScope = RestoreScope.ALL
    expected_record_tokens: dict[UUID, str] = Field(default_factory=dict)
    expected_link_tokens: dict[str, str] = Field(default_factory=dict)
    actor_id: str | None = None
    reason: str
    idempotency_key: str
    confirmation: bool = False


class RestoreResult(MutationHistoryModel):
    status: RestoreResultStatus
    request_id: UUID | None = None
    event_id: UUID | None = None
    target_event_id: UUID
    conflict_reason: str | None = None
    conflict_details: dict[str, Any] = Field(default_factory=dict)


def semantic_snapshot(
    record: Any,
    *,
    workspace_ids: Sequence[Any] | None = None,
    lineage: dict[str, Any] | None = None,
    mutation_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return mutation-relevant state, intentionally excluding access telemetry."""
    return record_snapshot(
        record,
        workspace_ids=workspace_ids,
        lineage=lineage,
        mutation_metadata=mutation_metadata,
    )


def semantic_snapshot_token(
    record: Any,
    *,
    workspace_ids: Sequence[Any] | None = None,
    lineage: dict[str, Any] | None = None,
    mutation_metadata: dict[str, Any] | None = None,
) -> str:
    """Return the canonical token for a semantic record snapshot."""
    return record_token(
        record,
        workspace_ids=workspace_ids,
        lineage=lineage,
        mutation_metadata=mutation_metadata,
    )


# Short aliases are useful at storage boundaries without duplicating the contract.
record_semantic_snapshot = semantic_snapshot
record_semantic_token = semantic_snapshot_token


def has_active_protection(protections: Iterable[Protection]):
    return any(is_protection_active(protection.expires_at) for protection in protections)
