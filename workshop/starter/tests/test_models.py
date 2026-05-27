import pytest
from pydantic import ValidationError

from backend.app.models import CacheScope, DemoRequest, TelemetryEvent, TokenUsage


def test_demo_request_rejects_short_prompt():
    with pytest.raises(ValidationError):
        DemoRequest(prompt="x", user_id="user-1", session_id="session-1", cache_scope=CacheScope.GLOBAL)


def test_token_usage_auto_recomputes_total_tokens():
    usage = TokenUsage(prompt_tokens=11, completion_tokens=7, total_tokens=999)
    assert usage.total_tokens == 18


def test_telemetry_event_validates_total_token_consistency():
    with pytest.raises(ValidationError):
        TelemetryEvent(
            user_id="user-1",
            session_id="session-1",
            prompt="wire auth policy",
            cache_enabled=True,
            cache_scope=CacheScope.GLOBAL,
            source="llm",
            similarity_score=0.0,
            latency_ms=123.4,
            prompt_tokens=9,
            completion_tokens=8,
            total_tokens=999,
            estimated_cost_usd=0.0001,
            actual_saved_usd=0.0,
            potential_saved_usd=0.0,
        )


def test_demo_request_normalizes_location():
    req = DemoRequest(prompt="Tell me about leave policy", user_id="user-1", session_id="session-1", location="apac")
    assert req.location == "APAC"


def test_demo_request_supports_region_alias_for_location():
    req = DemoRequest(prompt="Tell me about leave policy", user_id="user-1", session_id="session-1", region="latam")
    assert req.location == "LATAM"
