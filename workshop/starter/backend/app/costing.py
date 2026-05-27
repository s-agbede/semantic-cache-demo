from __future__ import annotations

"""Token-cost utility helpers.

Pricing values come from environment settings so workshops can simulate
different model-cost assumptions without code changes.
"""

from .config import settings
from .models import TokenUsage


def estimate_cost_usd(token_usage: TokenUsage) -> float:
    in_cost = (token_usage.prompt_tokens / 1_000_000) * settings.prompt_price_in_per_million
    out_cost = (token_usage.completion_tokens / 1_000_000) * settings.completion_price_out_per_million
    return round(in_cost + out_cost, 8)
