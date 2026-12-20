from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from mcp_memory.core.providers.interfaces import ProviderTokenUsage
from mcp_memory.operational_store_rows import ProviderAdmissionStateRecord

_UNSET = ...


@dataclass
class RecordedCall:
    task_name: str | None
    task_id: str | None
    request_id: str | None
    provider_key: str
    provider_name: str
    model_name: str
    status: str
    duration_seconds: float
    created_at: float
    error_text: str | None
    reason_category: str | None = None
    reason_code: str | None = None
    retry_delay_seconds: float | None = None
    token_usage: ProviderTokenUsage | None = None
    execution_epoch: int | None = None
    attempt: int | None = None
    attempt_identity: str | None = None
    curation_packet_id: str | None = None
    subprocess_pid: int | None = None


@dataclass
class RecordedConversation:
    request_id: str
    attempt: int
    execution_epoch: int | None
    attempt_identity: str | None
    curation_packet_id: str | None
    task_name: str | None
    task_id: str | None
    provider_key: str
    provider_name: str
    model_name: str
    subprocess_pid: int | None
    prompt_text: str
    response_text: str
    parsed: Mapping[str, object] | None
    status: str
    error_text: str | None
    started_at: float
    completed_at: float
    reason_category: str | None = None
    reason_code: str | None = None
    retry_delay_seconds: float | None = None
    token_usage: ProviderTokenUsage | None = None

    @property
    def input_tokens(self) -> int | None:
        return None if self.token_usage is None else self.token_usage.input_tokens

    @property
    def output_tokens(self) -> int | None:
        return None if self.token_usage is None else self.token_usage.output_tokens

    @property
    def total_tokens(self) -> int | None:
        return None if self.token_usage is None else self.token_usage.total_tokens

    @property
    def duration_seconds(self) -> float:
        return self.completed_at - self.started_at


# Counts exclude skipped calls and include calls at the window start. Conversations are keyed by
# (request_id, attempt) as in the store, while conversation_writes keeps every write.
class RecordingProviderUsage:
    def __init__(self) -> None:
        self.calls: list[RecordedCall] = []
        self.conversation_writes: list[RecordedConversation] = []
        self.conversations: list[RecordedConversation] = []
        self.admission_states: dict[tuple[str, str], ProviderAdmissionStateRecord] = {}

    def get_active_admission_state(
        self,
        *,
        provider_key: str,
        model_name: str,
        now: float | None = None,
    ) -> ProviderAdmissionStateRecord | None:
        current_time = time.time() if now is None else now
        state = self.admission_states.get((provider_key, model_name))
        if state is None or state.active_until <= current_time:
            return None
        return state

    def count_recent_calls(
        self,
        *,
        provider_keys: list[str],
        now: float | None = None,
        window_seconds: float = 86400.0,
    ) -> int:
        cutoff = (time.time() if now is None else now) - window_seconds
        return sum(
            1
            for call in self.calls
            if call.provider_key in provider_keys and call.created_at >= cutoff and call.status != "skipped"
        )

    def count_recent_model_calls(
        self,
        *,
        model_names: list[str],
        now: float | None = None,
        window_seconds: float = 600.0,
    ) -> int:
        cutoff = (time.time() if now is None else now) - window_seconds
        return sum(
            1
            for call in self.calls
            if call.model_name in model_names and call.created_at >= cutoff and call.status != "skipped"
        )

    def record_call(
        self,
        *,
        task_name: str | None,
        task_id: str | None,
        execution_epoch: int | None = None,
        curation_packet_id: str | None = None,
        request_id: str | None,
        attempt: int | None = None,
        attempt_identity: str | None = None,
        subprocess_pid: int | None,
        provider_key: str,
        provider_name: str,
        model_name: str,
        status: str,
        duration_seconds: float,
        created_at: float,
        error_text: str | None,
        reason_category: str | None = None,
        reason_code: str | None = None,
        retry_delay_seconds: float | None = None,
        token_usage: ProviderTokenUsage | None = None,
    ) -> None:
        self.calls.append(
            RecordedCall(
                task_name=task_name,
                task_id=task_id,
                request_id=request_id,
                provider_key=provider_key,
                provider_name=provider_name,
                model_name=model_name,
                status=status,
                duration_seconds=duration_seconds,
                created_at=created_at,
                error_text=error_text,
                reason_category=reason_category,
                reason_code=reason_code,
                retry_delay_seconds=retry_delay_seconds,
                token_usage=token_usage,
                execution_epoch=execution_epoch,
                attempt=attempt,
                attempt_identity=attempt_identity,
                curation_packet_id=curation_packet_id,
                subprocess_pid=subprocess_pid,
            )
        )

    def record_conversation(
        self,
        *,
        request_id: str,
        attempt: int,
        task_name: str | None,
        task_id: str | None,
        execution_epoch: int | None = None,
        curation_packet_id: str | None = None,
        attempt_identity: str | None = None,
        provider_key: str,
        provider_name: str,
        model_name: str,
        subprocess_pid: int | None,
        prompt_text: str,
        response_text: str,
        parsed: Mapping[str, object] | None,
        status: str,
        error_text: str | None,
        reason_category: str | None = None,
        reason_code: str | None = None,
        retry_delay_seconds: float | None = None,
        token_usage: ProviderTokenUsage | None = None,
        started_at: float,
        completed_at: float,
    ) -> None:
        conversation = RecordedConversation(
            request_id=request_id,
            attempt=attempt,
            execution_epoch=execution_epoch,
            attempt_identity=attempt_identity,
            curation_packet_id=curation_packet_id,
            task_name=task_name,
            task_id=task_id,
            provider_key=provider_key,
            provider_name=provider_name,
            model_name=model_name,
            subprocess_pid=subprocess_pid,
            prompt_text=prompt_text,
            response_text=response_text,
            parsed=parsed,
            status=status,
            error_text=error_text,
            started_at=started_at,
            completed_at=completed_at,
            reason_category=reason_category,
            reason_code=reason_code,
            retry_delay_seconds=retry_delay_seconds,
            token_usage=token_usage,
        )
        self.conversation_writes.append(conversation)
        self.conversations = [
            stored
            for stored in self.conversations
            if (stored.request_id, stored.attempt) != (request_id, attempt)
        ]
        self.conversations.append(conversation)

    def touch_running_conversation(
        self,
        *,
        request_id: str,
        completed_at: float | None = None,
        subprocess_pid: int | None | object = _UNSET,
    ) -> int:
        touched = 0
        for conversation in self._running(request_id=request_id):
            if completed_at is not None:
                conversation.completed_at = completed_at
            if subprocess_pid is not _UNSET:
                assert subprocess_pid is None or isinstance(subprocess_pid, int)
                conversation.subprocess_pid = subprocess_pid
            touched += 1
        return touched

    def finalize_running_conversation(
        self,
        *,
        request_id: str,
        status: str,
        error_text: str | None,
        reason_category: str | None = None,
        reason_code: str | None = None,
        retry_delay_seconds: float | None = None,
        completed_at: float | None = None,
        response_text: str | object = _UNSET,
        parsed: Mapping[str, object] | None | object = _UNSET,
    ) -> int:
        finalized = 0
        for conversation in self._running(request_id=request_id):
            self._finalize(
                conversation,
                status=status,
                error_text=error_text,
                reason_category=reason_category,
                reason_code=reason_code,
                retry_delay_seconds=retry_delay_seconds,
                completed_at=completed_at,
                response_text=response_text,
                parsed=parsed,
            )
            finalized += 1
        return finalized

    def upsert_admission_state(
        self,
        *,
        provider_key: str,
        model_name: str,
        reason_category: str,
        reason_code: str,
        error_text: str | None,
        retry_delay_seconds: float | None,
        active_until: float,
        updated_at: float,
    ) -> None:
        self.admission_states[(provider_key, model_name)] = ProviderAdmissionStateRecord(
            provider_key=provider_key,
            model_name=model_name,
            reason_category=reason_category,
            reason_code=reason_code,
            error_text=error_text,
            retry_delay_seconds=retry_delay_seconds,
            active_until=active_until,
            updated_at=updated_at,
        )

    def clear_admission_state(self, *, provider_key: str, model_name: str) -> None:
        self.admission_states.pop((provider_key, model_name), None)

    def get_conversation(self, request_id: str) -> list[RecordedConversation]:
        return [conversation for conversation in self.conversations if conversation.request_id == request_id]

    def list_conversations(
        self,
        *,
        workspace_id: str | None | object = _UNSET,
        request_id: str | None = None,
        task_id: str | None = None,
        task_name: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> Sequence[RecordedConversation]:
        matches = [
            conversation
            for conversation in self.conversations
            if (request_id is None or conversation.request_id == request_id)
            and (task_id is None or conversation.task_id == task_id)
            and (task_name is None or conversation.task_name == task_name)
            and (status is None or conversation.status == status)
        ]
        matches.sort(key=lambda conversation: conversation.started_at, reverse=True)
        return matches[:limit]

    def reconcile_running_task_conversations(
        self,
        *,
        task_id: str,
        status: str,
        error_text: str | None,
        reason_category: str | None = None,
        reason_code: str | None = None,
        retry_delay_seconds: float | None = None,
        completed_at: float | None = None,
    ) -> int:
        reconciled = 0
        for conversation in self.conversations:
            if conversation.task_id == task_id and conversation.status == "running":
                self._finalize(
                    conversation,
                    status=status,
                    error_text=error_text,
                    reason_category=reason_category,
                    reason_code=reason_code,
                    retry_delay_seconds=retry_delay_seconds,
                    completed_at=completed_at,
                    response_text=_UNSET,
                    parsed=_UNSET,
                )
                reconciled += 1
        return reconciled

    def _running(self, *, request_id: str) -> list[RecordedConversation]:
        return [
            conversation
            for conversation in self.conversations
            if conversation.request_id == request_id and conversation.status == "running"
        ]

    @staticmethod
    def _finalize(
        conversation: RecordedConversation,
        *,
        status: str,
        error_text: str | None,
        reason_category: str | None,
        reason_code: str | None,
        retry_delay_seconds: float | None,
        completed_at: float | None,
        response_text: str | object,
        parsed: Mapping[str, object] | None | object,
    ) -> None:
        conversation.status = status
        conversation.error_text = error_text
        conversation.reason_category = reason_category
        conversation.reason_code = reason_code
        conversation.retry_delay_seconds = retry_delay_seconds
        conversation.completed_at = completed_at if completed_at is not None else time.time()
        if response_text is not _UNSET:
            assert isinstance(response_text, str)
            conversation.response_text = response_text
        if parsed is not _UNSET:
            assert parsed is None or isinstance(parsed, Mapping)
            conversation.parsed = parsed
