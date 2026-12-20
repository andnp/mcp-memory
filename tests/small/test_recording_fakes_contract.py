"""Hold the recording fakes to the same contracts as the Postgres stores."""

from __future__ import annotations

from typing import cast

import pytest

from tests.small.provider_usage_conversation_contract import (
    ProviderUsageConversationRepositoryLike,
    assert_preserves_first_terminal_conversation_finalization,
)
from tests.small.recording_provider_usage import RecordingProviderUsage
from tests.small.recording_task_execution_attempts import RecordingTaskExecutionAttempts
from tests.small.task_execution_attempt_contract import (
    assert_preserves_first_terminal_reason_on_late_finish,
    assert_records_attempt_lifecycle,
    assert_reopens_terminal_attempt_for_new_provider_call,
)

pytestmark = pytest.mark.small


@pytest.mark.parametrize(
    "contract",
    [
        assert_records_attempt_lifecycle,
        assert_preserves_first_terminal_reason_on_late_finish,
        assert_reopens_terminal_attempt_for_new_provider_call,
    ],
)
def test_recording_task_execution_attempts_meet_attempt_contract(contract) -> None:
    contract(RecordingTaskExecutionAttempts)


def test_recording_provider_usage_meets_conversation_contract() -> None:
    # The fake returns its own conversation records, which carry the fields the contract reads.
    assert_preserves_first_terminal_conversation_finalization(
        lambda: cast(ProviderUsageConversationRepositoryLike, RecordingProviderUsage())
    )
