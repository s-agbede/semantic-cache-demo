from fastapi.testclient import TestClient

from backend.app.llm import LLMResponse
from backend.app.main import app, service
from backend.app.models import TokenUsage


client = TestClient(app)


class FakeLLM:
    def generate(self, prompt: str) -> LLMResponse:
        return LLMResponse(
            text=f"answer::{prompt}",
            usage=TokenUsage(prompt_tokens=60, completion_tokens=30, total_tokens=90),
            storage_decision="none",
        )


def _chat_payload(prompt: str) -> dict:
    return {
        "prompt": prompt,
        "user_id": "user-test",
        "session_id": "session-test",
        "cache_enabled": True,
        "cache_scope": "global",
    }


def test_root_redirect_and_ui_route():
    root = client.get("/", follow_redirects=False)
    assert root.status_code in {307, 308}
    assert root.headers["location"] == "/ui"

    ui = client.get("/ui")
    assert ui.status_code in {200, 503}
    if ui.status_code == 200:
        assert 'id="root"' in ui.text
    else:
        assert "Frontend build not found" in ui.text


def test_ui_spa_fallback_route():
    res = client.get("/ui/some/client/route")
    assert res.status_code in {200, 503}
    if res.status_code == 200:
        assert "text/html" in res.headers.get("content-type", "")


def test_legacy_ui_transport_routes_removed():
    chat_post = client.post("/ui/api/chat", json={})
    assert chat_post.status_code in {404, 405}

    # Under SPA fallback, unknown /ui/* GET routes may return index HTML.
    legacy_get = client.get("/ui/api/health")
    assert legacy_get.status_code in {200, 503}
    if legacy_get.status_code == 200:
        assert "text/html" in legacy_get.headers.get("content-type", "")

    assert client.get("/api/configure").status_code == 404
    assert client.post("/api/chat", json={}).status_code == 404
    assert client.get("/admin/workshop").status_code == 404


def test_chat_response_includes_stage_timing_fields_for_miss_then_hit_with_workshop_writeback():
    service.llm = FakeLLM()
    service.set_live_writeback_policy(True)
    client.post("/admin/workshop/reset?reseed=false")

    prompt = "Explain paid time off in simple terms."

    first = client.post("/chat", json=_chat_payload(prompt))
    assert first.status_code == 200
    first_result = first.json()["result"]
    assert first_result["source"] == "llm"

    for field in (
        "cache_lookup_ms",
        "retrieval_ms",
        "llm_generation_ms",
        "post_processing_ms",
        "total_ms",
    ):
        assert field in first_result
        assert first_result[field] >= 0.0

    second = client.post("/chat", json=_chat_payload(prompt))
    assert second.status_code == 200
    second_result = second.json()["result"]
    assert second_result["source"] == "cache"
    assert second_result["llm_generation_ms"] == 0.0
    assert second_result["total_ms"] >= 0.0
