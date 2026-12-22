from __future__ import annotations

import pytest

from mcp_memory.core.ports.journal import RepeatedClaimSummary
from mcp_memory.management.pipeline_alerts import claim_loop_alert

pytestmark = pytest.mark.small


def test_claim_loop_alert_is_absent_without_repeated_thoughts() -> None:
    """No alert appears when no pending thought exceeds the claim limit."""
    assert claim_loop_alert(RepeatedClaimSummary(count=0, highest_claim_count=0)) is None


def test_claim_loop_alert_reports_thought_count_and_highest_claim_count() -> None:
    """The alert names how many thoughts are looping and the highest claim count among them."""
    alert = claim_loop_alert(RepeatedClaimSummary(count=2, highest_claim_count=5))

    assert alert is not None
    assert alert.key == "thought_claim_loop"
    assert alert.message == "2 pending thought(s) claimed more than 3 times; highest claim count is 5"
