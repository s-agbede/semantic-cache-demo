import logging

from backend.app.models import CacheScope, DemoRequest, TokenUsage
from backend.app.service import DemoService
from backend.app.llm import LLMResponse


class FakeLLM:
    def generate(self, prompt: str) -> LLMResponse:
        return LLMResponse(
            text=f"answer::{prompt}",
            usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )


def test_service_logs_llm_and_cache_paths(caplog):
    svc = DemoService(llm=FakeLLM())
    svc.cache.store_with_metadata(
        prompt="How many annual leave days do employees get each year?",
        answer="Seeded response",
        scope=CacheScope.GLOBAL.value,
        user_id="seed-user",
        metadata={},
        origin="faq_seed",
    )
    req = DemoRequest(
        prompt="How many annual leave days do employees get each year?",
        user_id="user-1",
        session_id="session-1",
        cache_enabled=True,
        cache_scope=CacheScope.GLOBAL,
    )
    svc.set_cache_threshold(0.95)

    with caplog.at_level(logging.INFO):
        svc.chat(req)
        svc.chat(
            DemoRequest(
                prompt="Explain Fibonacci numbers.",
                user_id="user-1",
                session_id="session-1",
                cache_enabled=True,
                cache_scope=CacheScope.GLOBAL,
            )
        )

    messages = [record.getMessage() for record in caplog.records]
    assert any("source=llm" in message for message in messages)
    assert any("source=cache" in message for message in messages)
