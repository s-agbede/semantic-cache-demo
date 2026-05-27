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


class CrashLLM:
    def generate(self, prompt: str) -> LLMResponse:  # pragma: no cover - should not be called
        raise AssertionError(f"LLM should not be called, prompt={prompt}")


def make_req(
    prompt: str,
    user: str,
    session: str,
    enabled: bool = True,
    scope: CacheScope = CacheScope.GLOBAL,
    location: str | None = None,
):
    return DemoRequest(
        prompt=prompt,
        user_id=user,
        session_id=session,
        cache_enabled=enabled,
        cache_scope=scope,
        location=location,
    )


def test_global_cache_reused_across_users():
    svc = DemoService(llm=CrashLLM())
    svc.cache.clear()
    svc.cache.store_with_metadata(
        prompt="How many vacation days do employees get?",
        answer="Employees get 20 vacation days per year.",
        scope=CacheScope.GLOBAL.value,
        user_id="seed-user",
        metadata={},
        origin="faq_seed",
    )

    first = svc.chat(make_req("How many vacation days do employees get?", "usr1", "ses1", enabled=True))
    second = svc.chat(make_req("How many vacation days do employees get?", "usr2", "ses2", enabled=True))

    assert first.result.source.value == "cache"
    assert second.result.source.value == "cache"


def test_miss_without_storage_tool_is_written_back_for_workshop_reuse():
    svc = DemoService(llm=FakeLLM())
    svc.cache.clear()
    req = make_req("What is the bereavement leave policy?", "usr1", "ses1", enabled=True)

    first = svc.chat(req)
    second = svc.chat(req)

    assert first.result.source.value == "llm"
    assert first.result.cache_write_status in {"stored_to_cache", "already_in_cache"}
    assert second.result.source.value == "cache"


def test_shadow_mode_tracks_potential_savings():
    svc = DemoService(llm=FakeLLM())
    svc.cache.clear()
    svc.cache.store_with_metadata(
        prompt="How many sick days do employees get?",
        answer="Employees get 10 sick days per year.",
        scope=CacheScope.GLOBAL.value,
        user_id="seed-user",
        metadata={},
        origin="faq_seed",
    )

    off = svc.chat(make_req("How many sick days do employees get?", "usr1", "ses1", enabled=False))

    assert off.result.source.value == "llm"
    assert off.result.potential_saved_usd > 0
    session = svc.telemetry.session_metrics("ses1")
    assert session.llm_call_count == 1


def test_location_scoped_cache_is_reused_within_same_location():
    svc = DemoService(llm=CrashLLM())
    svc.cache.clear()
    svc.cache.store_with_metadata(
        prompt="How many vacation days do employees get?",
        answer="EMEA employees get 25 vacation days per year.",
        scope=CacheScope.GLOBAL_USER_FILTER.value,
        user_id="seed-user",
        metadata={"location": "EMEA"},
        origin="faq_seed",
    )

    first = svc.chat(make_req("How many vacation days do employees get?", "usr1", "ses1", enabled=True, location="EMEA"))
    second = svc.chat(make_req("How many vacation days do employees get?", "usr2", "ses2", enabled=True, location="EMEA"))

    assert first.result.source.value == "cache"
    assert second.result.source.value == "cache"


def test_location_scoped_cache_does_not_leak_across_locations():
    svc = DemoService(llm=FakeLLM())
    svc.cache.clear()
    svc.cache.store_with_metadata(
        prompt="How many vacation days do employees get?",
        answer="EMEA employees get 25 vacation days per year.",
        scope=CacheScope.GLOBAL_USER_FILTER.value,
        user_id="seed-user",
        metadata={"location": "EMEA"},
        origin="faq_seed",
    )

    emea = svc.chat(make_req("How many vacation days do employees get?", "usr1", "ses1", enabled=True, location="EMEA"))
    apac = svc.chat(make_req("How many vacation days do employees get?", "usr2", "ses2", enabled=True, location="APAC"))

    assert emea.result.source.value == "cache"
    assert apac.result.source.value == "llm"


def test_unknown_location_normalizes_to_global_and_hits_global_cache():
    svc = DemoService(llm=CrashLLM())
    svc.cache.clear()
    svc.cache.store_with_metadata(
        prompt="How many sick days do employees get?",
        answer="Employees get 10 sick days per year.",
        scope=CacheScope.GLOBAL.value,
        user_id="seed-user",
        metadata={},
        origin="faq_seed",
    )

    result = svc.chat(make_req("How many sick days do employees get?", "usr1", "ses1", enabled=True, location="NA"))
    assert result.result.source.value == "cache"


def test_location_scoped_miss_falls_back_to_global_cache():
    svc = DemoService(llm=CrashLLM())
    svc.cache.clear()
    svc.cache.store_with_metadata(
        prompt="What is bereavement leave?",
        answer="Employees may take up to 5 paid days of bereavement leave.",
        scope=CacheScope.GLOBAL.value,
        user_id="seed-user",
        metadata={},
        origin="faq_seed",
    )

    result = svc.chat(make_req("What is bereavement leave?", "usr1", "ses1", enabled=True, location="EMEA"))
    assert result.result.source.value == "cache"
