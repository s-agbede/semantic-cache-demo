from backend.app.llm import LLMResponse
from backend.app.models import CacheScope, DemoRequest, TokenUsage
from backend.app.service import DemoService


class FakeLLM:
    def generate(self, prompt: str) -> LLMResponse:
        return LLMResponse(
            text=f"answer::{prompt}",
            usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            storage_decision="none",
        )


def _req(prompt: str, enabled: bool = True) -> DemoRequest:
    return DemoRequest(
        prompt=prompt,
        user_id="user-1",
        session_id="session-1",
        cache_enabled=enabled,
        cache_scope=CacheScope.GLOBAL,
    )


def test_seed_from_sample_faq_enables_cache_hits():
    svc = DemoService(llm=FakeLLM())
    svc.cache.clear()
    seeded = svc.seed_cache_from_faq()
    assert seeded.inserted > 0

    hit = svc.chat(_req("How many vacation days do employees get?", enabled=True))
    assert hit.result.source.value == "cache"


def test_runtime_miss_then_repeated_prompt_hits_after_workshop_writeback():
    svc = DemoService(llm=FakeLLM())
    svc.cache.clear()
    first = svc.chat(_req("What is the policy for unpaid personal leave?"))
    second = svc.chat(_req("What is the policy for unpaid personal leave?"))

    assert first.result.source.value == "llm"
    assert first.result.cache_write_status in {"stored_to_cache", "already_in_cache"}
    assert second.result.source.value == "cache"


def test_live_writeback_can_be_disabled():
    svc = DemoService(llm=FakeLLM())
    svc.cache.clear()
    svc.set_live_writeback_policy(False)

    req = _req("What wellness resources are available?")
    first = svc.chat(req)
    second = svc.chat(req)

    assert first.result.source.value == "llm"
    assert first.result.cache_write_status == "not_written"
    assert second.result.source.value == "llm"
