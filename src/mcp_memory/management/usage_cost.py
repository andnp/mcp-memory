from __future__ import annotations

from mcp_memory.config import ModelPrice

_TOKENS_PER_PRICE_UNIT = 1_000_000


def estimate_usage_cost(
    prices: dict[str, ModelPrice],
    *,
    model_name: str,
    input_tokens: int,
    cached_input_tokens: int,
    cache_write_tokens: int,
    output_tokens: int,
) -> float | None:
    price = prices.get(model_name)
    if price is None:
        return None
    uncached_input_tokens = input_tokens - cached_input_tokens - cache_write_tokens
    billed = (
        uncached_input_tokens * price.input
        + cache_write_tokens * price.cache_write
        + cached_input_tokens * price.cached_input
        + output_tokens * price.output
    )
    return billed / _TOKENS_PER_PRICE_UNIT
