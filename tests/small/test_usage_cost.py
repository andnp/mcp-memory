import pytest

from mcp_memory.config import ModelPrice
from mcp_memory.management.usage_cost import estimate_usage_cost

pytestmark = pytest.mark.small

PRICES = {"gpt-6-luna": ModelPrice(input=10, cached_input=1, cache_write=12, output=50)}


def test_cost_prices_each_token_class_separately() -> None:
    """Input includes cached and cache-write tokens, so only the remainder is billed at the input rate."""
    cost = estimate_usage_cost(
        PRICES,
        model_name="gpt-6-luna",
        input_tokens=1000,
        cached_input_tokens=200,
        cache_write_tokens=100,
        output_tokens=500,
    )

    assert cost == pytest.approx((700 * 10 + 100 * 12 + 200 * 1 + 500 * 50) / 1_000_000)


def test_cost_is_zero_when_no_tokens_were_used() -> None:
    """A model with a known price but no traffic costs nothing rather than being treated as unpriced."""
    cost = estimate_usage_cost(
        PRICES,
        model_name="gpt-6-luna",
        input_tokens=0,
        cached_input_tokens=0,
        cache_write_tokens=0,
        output_tokens=0,
    )

    assert cost == 0.0


def test_cost_is_none_for_a_model_without_a_price() -> None:
    """Unknown models stay unpriced so totals can report partial coverage instead of guessing."""
    cost = estimate_usage_cost(
        PRICES,
        model_name="gpt-4.1",
        input_tokens=1000,
        cached_input_tokens=0,
        cache_write_tokens=0,
        output_tokens=1000,
    )

    assert cost is None
