from backend.app.llm import LLMResponse
from backend.app.models import CacheScope, TokenUsage
from backend.app.service import DemoService


class FakeLLM:
    def generate(self, prompt: str) -> LLMResponse:
        return LLMResponse(
            text=f"answer::{prompt}",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


def test_primary_cache_tool_stores_with_ttl():
    svc = DemoService(llm=FakeLLM())
    svc.cache.clear()

    inserted = svc._store_primary_cache_tool("What is PTO?", "PTO means paid time off.", {}, 120, "stable glossary answer")
    assert inserted is True

    match = svc.cache.lookup_with_metadata(
        prompt="What is PTO?",
        scope=CacheScope.GLOBAL.value,
        user_id="user-1",
        metadata={},
    )
    assert match.hit is True
    assert match.answer == "PTO means paid time off."
    assert (match.provenance or {}).get("model_rationale") == "stable glossary answer"


def test_primary_cache_tool_stores_location_scoped_when_filter_present():
    svc = DemoService(llm=FakeLLM())
    svc.cache.clear()

    inserted = svc._store_primary_cache_tool(
        "How many vacation days in EMEA?",
        "EMEA employees receive 25 vacation days.",
        {"location": "emea"},
        120,
        "location-specific policy answer",
    )
    assert inserted is True

    match = svc.cache.lookup_with_metadata(
        prompt="How many vacation days in EMEA?",
        scope=CacheScope.GLOBAL_USER_FILTER.value,
        user_id="user-1",
        metadata={"location": "EMEA"},
    )
    assert match.hit is True
    assert match.answer == "EMEA employees receive 25 vacation days."
