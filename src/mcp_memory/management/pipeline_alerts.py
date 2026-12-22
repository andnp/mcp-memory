from __future__ import annotations

from dataclasses import dataclass

from mcp_memory.core.ports.journal import RepeatedClaimSummary

CLAIM_LOOP_CLAIM_LIMIT = 3


@dataclass(frozen=True)
class PipelineAlert:
    key: str
    message: str


def claim_loop_alert(summary: RepeatedClaimSummary) -> PipelineAlert | None:
    if summary.count == 0:
        return None
    return PipelineAlert(
        key="thought_claim_loop",
        message=(
            f"{summary.count} pending thought(s) claimed more than {CLAIM_LOOP_CLAIM_LIMIT} times; "
            f"highest claim count is {summary.highest_claim_count}"
        ),
    )
