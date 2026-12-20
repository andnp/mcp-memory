from dataclasses import replace

import pytest

from mcp_memory.config import DEFAULT_MODEL_PRICES
from mcp_memory.management.overview_reporting import build_cost_totals, build_provider_usage, build_token_usage_summary
from mcp_memory.operational_store_rows import ProviderUsageSummary

pytestmark = pytest.mark.small


class _UsageRepo:
    def __init__(self, summaries: list[ProviderUsageSummary]) -> None:
        self._summaries = summaries

    def summarize_usage(self, *, workspace_id: str | None) -> list[ProviderUsageSummary]:
        return self._summaries


def _summary(model_name: str, *, calls_last_day: int = 1, **tokens: int) -> ProviderUsageSummary:
    base = ProviderUsageSummary(
        task_name="curate",
        provider_key="copilot-sdk",
        provider_name="Copilot",
        model_name=model_name,
        calls_last_hour=0,
        calls_last_day=calls_last_day,
        failures_last_hour=0,
        failures_last_day=0,
        skips_last_hour=0,
        skips_last_day=0,
        avg_duration_last_hour=0.0,
        avg_duration_last_day=0.0,
    )
    return replace(base, **tokens)


def test_provider_usage_rows_price_each_window_from_the_model_price() -> None:
    """Hour and day costs come from each window's own token counts, not from the day total."""
    repo = _UsageRepo(
        [
            _summary(
                "gpt-6-luna",
                input_tokens_last_hour=1000,
                cached_input_tokens_last_hour=200,
                cache_write_tokens_last_hour=100,
                output_tokens_last_hour=500,
                input_tokens_last_day=2000,
                output_tokens_last_day=1000,
            )
        ]
    )

    [row] = build_provider_usage(repo.summarize_usage(workspace_id=None), DEFAULT_MODEL_PRICES)

    assert row.cost_last_hour == pytest.approx((700 * 10 + 100 * 12 + 200 * 1 + 500 * 50) / 1_000_000)
    assert row.cost_last_day == pytest.approx((2000 * 10 + 1000 * 50) / 1_000_000)


def test_provider_usage_rows_leave_cost_unset_for_unpriced_models() -> None:
    """A model outside the price table shows no cost rather than an estimate."""
    repo = _UsageRepo([_summary("gpt-4.1", input_tokens_last_day=1000, output_tokens_last_day=1000)])

    [row] = build_provider_usage(repo.summarize_usage(workspace_id=None), DEFAULT_MODEL_PRICES)

    assert row.cost_last_hour is None
    assert row.cost_last_day is None


def test_cost_totals_sum_priced_rows_and_count_unpriced_calls() -> None:
    """Totals cover only priced rows, and unpriced calls are counted so the total is not read as complete."""
    repo = _UsageRepo(
        [
            _summary("gpt-6-luna", calls_last_day=3, input_tokens_last_day=1000, output_tokens_last_day=1000),
            _summary("gpt-5.6-luna", calls_last_day=2, input_tokens_last_day=1000, output_tokens_last_day=500),
            _summary("gpt-4.1", calls_last_day=4, input_tokens_last_day=9000, output_tokens_last_day=9000),
        ]
    )
    rows = build_provider_usage(repo.summarize_usage(workspace_id=None), DEFAULT_MODEL_PRICES)

    cost_last_hour, cost_last_day, unpriced_calls_last_day = build_cost_totals(rows)

    assert cost_last_hour == 0.0
    assert cost_last_day == pytest.approx(
        (1000 * 10 + 1000 * 50) / 1_000_000 + (1000 * 20 + 500 * 120) / 1_000_000
    )
    assert unpriced_calls_last_day == 4


def test_token_usage_totals_add_up_every_provider_row() -> None:
    """Overview token totals sum all rows, so a second provider is not dropped from the headline numbers."""
    repo = _UsageRepo(
        [
            _summary("gpt-6-luna", calls_last_day=2, output_tokens_last_day=300, total_tokens_last_day=1000),
            _summary("gpt-5.6-luna", calls_last_day=1, output_tokens_last_day=200, total_tokens_last_day=500),
        ]
    )

    rows = build_provider_usage(repo.summarize_usage(workspace_id=None), DEFAULT_MODEL_PRICES)
    token_usage = build_token_usage_summary(rows)

    assert token_usage.provider_calls_last_day == 3
    assert token_usage.output_tokens_last_day == 500
    assert token_usage.total_tokens_last_day == 1500
