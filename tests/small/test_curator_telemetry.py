from __future__ import annotations

import pytest

from mcp_memory.core.curator_telemetry import (
    CuratorProviderAggregation,
    CuratorTokenTotals,
    aggregate_provider_attempts,
    classify_quality_utility,
    project_curator_telemetry,
)
from mcp_memory.management.reporting_rows import build_task_result_view
from mcp_memory.operational_store_rows import ProviderUsageSample

pytestmark = pytest.mark.small


def _sample(identity: str | None, *, status: str, created_at: float, attempt: int | None = 1) -> ProviderUsageSample:
    return ProviderUsageSample(
        task_name="memory-curator",
        task_id="task-1" if identity else None,
        execution_epoch=3 if identity else None,
        request_id="request-1" if identity else None,
        attempt=attempt,
        attempt_identity=identity,
        provider_key="provider",
        provider_name="Provider",
        model_name="model",
        status=status,
        duration_seconds=1.0,
        created_at=created_at,
        reason_code=None,
        total_tokens=100,
    )


def test_provider_attempt_aggregation_deduplicates_restart_rows() -> None:
    result = aggregate_provider_attempts(
        [
            _sample("task-1:3:req-1:1", status="running", created_at=1.0),
            _sample("task-1:3:req-1:1", status="success", created_at=2.0),
            _sample("task-1:3:req-2:2", status="error", created_at=3.0, attempt=2),
        ]
    )

    assert result.provider_attempts == 2
    assert result.failures == 1
    assert result.retries == 1
    assert result.token_totals.total_tokens == 200
    assert result.sessions.session_count == 1
    assert result.sessions.turn_count == 2
    assert result.sessions.max_turns_per_session == 2


def test_provider_attempt_aggregation_surfaces_missing_identity() -> None:
    result = aggregate_provider_attempts([_sample(None, status="success", created_at=1.0)])

    assert result.provider_attempts == 0
    assert result.unattributed_calls == 1


def test_task_result_projection_uses_persisted_evidence_over_provider_claims() -> None:
    view = build_task_result_view(
        {
            "tool_calls_executed": 3,
            "mutations": 2,
            "verified_mutation_count": 2,
            "curation_campaign_result": {
                "tool_calls_executed": 3,
                "productive_mutation_count": 2,
                "verified_mutation_count": 2,
                "provider_calls_used": 1,
                "provider_reported_tool_calls": 99,
                "provider_reported_mutations": 88,
                "quality_evidence": [{"useful_work": True}],
            },
        }
    )

    assert view.curator_telemetry is not None
    assert view.curator_telemetry.internal_tool_calls == 3
    assert view.curator_telemetry.productive_mutations == 2
    assert view.curator_telemetry.verified_mutations == 2
    assert view.curator_telemetry.quality_evidence == 1
    assert view.curator_telemetry.discrepancies.reported_mutations_delta == 86
    assert view.metadata.mutations == 2


@pytest.mark.parametrize(
    ("utility", "neutral_reason", "expected"),
    [
        (0.0, None, "neutral"),
        (-0.01, None, "regression"),
        (0.01, None, "improved"),
        (-0.01, "no_query", "neutral"),
    ],
)
def test_quality_classifier_preserves_neutral_denominator(
    utility: float,
    neutral_reason: str | None,
    expected: str,
) -> None:
    assert classify_quality_utility(utility, neutral_reason=neutral_reason) == expected


def test_task_projection_counts_composite_quality_denominators() -> None:
    view = build_task_result_view(
        {
            "curation_campaign_result": {
                "quality_evidence": [
                    {"retrieval_utility_delta": 0.0},
                    {"retrieval_utility_delta": -0.2, "content_quality_delta": 0.1},
                    {"engagement_utility_delta": 0.3},
                ]
            }
        }
    )

    assert view.curator_telemetry is not None
    assert view.curator_telemetry.quality_evidence == 3
    assert view.curator_telemetry.quality_neutral == 1
    assert view.curator_telemetry.quality_regressions == 1
    assert view.curator_telemetry.quality_improvements == 1


def test_task_projection_reports_action_to_quality_evidence_gaps() -> None:
    """Expose evidence-chain gaps as telemetry without changing outcomes."""
    view = build_task_result_view(
        {
            "curation_campaign_result": {
                "curation_receipts": [
                    {"action_id": "action-1"},
                    {"action_id": "action-2"},
                ],
                "quality_evidence": [
                    {"action_id": "action-2"},
                    {"action_id": "action-3"},
                    {},
                ],
            }
        }
    )

    assert view.curator_telemetry is not None
    assert view.curator_telemetry.evidence_chain.receipt_count == 2
    assert view.curator_telemetry.evidence_chain.quality_evidence_count == 3
    assert view.curator_telemetry.evidence_chain.matched_action_count == 1
    assert view.curator_telemetry.evidence_chain.receipts_without_quality_evidence == 1
    assert view.curator_telemetry.evidence_chain.quality_evidence_without_receipt == 1
    assert view.curator_telemetry.evidence_chain.quality_evidence_without_action_id == 1


def test_curator_telemetry_projects_token_economics_and_session_turns() -> None:
    """Report token denominators beside provider session turn counts."""
    telemetry = project_curator_telemetry(
        {
            "curation_campaign_result": {
                "verified_mutation_count": 2,
                "quality_evidence": [{"action_id": "action-1"}],
            }
        },
        provider=CuratorProviderAggregation(
            provider_attempts=2,
            token_totals=CuratorTokenTotals(
                input_tokens=1_000,
                cached_input_tokens=200,
                total_tokens=1_400,
            ),
        ),
    )

    assert telemetry.token_economics.uncached_input_tokens == 800
    assert telemetry.token_economics.tokens_per_provider_attempt == 700.0
    assert telemetry.token_economics.tokens_per_verified_mutation == 700.0
    assert telemetry.token_economics.tokens_per_quality_evidence == 1_400.0
    assert telemetry.sessions.session_count == 0
