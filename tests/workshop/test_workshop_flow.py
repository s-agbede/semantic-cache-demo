from __future__ import annotations

from uuid import uuid4

from fastapi.testclient import TestClient

from backend.app.llm import LLMClient, LLMResponse
from backend.app.main import app, service
from backend.app.models import CacheScope, DemoRequest, TokenUsage
from backend.app.service import DemoService


client = TestClient(app)


class FakeLLM:
    def generate(self, prompt: str, *, cache_query: str | None = None, profile_context: str | None = None) -> LLMResponse:
        _ = (cache_query, profile_context)
        return LLMResponse(
            text=f"workshop-answer::{prompt}",
            usage=TokenUsage(prompt_tokens=80, completion_tokens=40, total_tokens=120),
            storage_decision="none",
        )


def _chat_payload(prompt: str, *, user_id: str = "student-1", session_id: str = "lab-1") -> dict:
    return {
        "prompt": prompt,
        "user_id": user_id,
        "session_id": session_id,
        "cache_enabled": True,
        "cache_scope": "global",
    }


def test_cache_init_uses_redisvl_when_available():
    res = client.post(
        "/admin/cache/init",
        json={"similarity_threshold": 0.70, "enable_live_writeback": True},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["similarity_threshold"] == 0.70
    assert payload["cache_name"]

    status = client.get("/admin/cache/status")
    assert status.status_code == 200
    status_payload = status.json()
    assert status_payload["backend"] in {"redisvl", "memory"}
    if status_payload["backend"] != "redisvl":
        assert status_payload["reason"] is not None


def test_programmatic_add_entry_roundtrip():
    service.llm = FakeLLM()
    client.post("/admin/workshop/reset?reseed=false")
    client.post("/admin/cache/init", json={"similarity_threshold": 0.70})

    add = client.post(
        "/admin/cache/add-entry",
        json={"query": "What is PTO?", "response": "PTO means paid time off.", "ttl_seconds": 3600},
    )
    assert add.status_code == 200
    assert add.json()["inserted"] is True

    chat = client.post("/chat", json=_chat_payload("What is PTO?"))
    assert chat.status_code == 200
    assert chat.json()["result"]["source"] == "cache"


def test_miss_then_writeback_then_next_hit():
    service.llm = FakeLLM()
    client.post("/admin/workshop/reset?reseed=false")
    client.post("/admin/cache/init", json={"similarity_threshold": 0.70, "enable_live_writeback": True})

    prompt = f"unique-workshop-question-{uuid4().hex[:10]}"
    first = client.post("/chat", json=_chat_payload(prompt))
    assert first.status_code == 200
    first_result = first.json()["result"]
    assert first_result["source"] == "llm"
    assert first_result["cache_write_status"] in {"stored_to_cache", "already_in_cache"}

    second = client.post("/chat", json=_chat_payload(prompt))
    assert second.status_code == 200
    second_result = second.json()["result"]
    assert second_result["source"] == "cache"


def test_threshold_changes_hit_behavior():
    service.llm = FakeLLM()
    client.post("/admin/workshop/reset?reseed=false")
    client.post("/admin/cache/init", json={"similarity_threshold": 0.70, "enable_live_writeback": False})
    client.post("/admin/cache/live-writeback", json={"enabled": False})

    seed_query = "How many vacation days do employees get?"
    paraphrase_query = "How many vacation days are employees given?"
    response_text = "Employees receive 20 vacation days per year."

    add = client.post(
        "/admin/cache/add-entry",
        json={"query": seed_query, "response": response_text},
    )
    assert add.status_code == 200
    assert add.json()["inserted"] is True

    strict = client.post("/admin/cache-threshold", json={"similarity_threshold": 0.99})
    assert strict.status_code == 200

    miss = client.post("/chat", json=_chat_payload(paraphrase_query, session_id="threshold-lab"))
    assert miss.status_code == 200
    assert miss.json()["result"]["source"] == "llm"

    relaxed = client.post("/admin/cache-threshold", json={"similarity_threshold": 0.70})
    assert relaxed.status_code == 200

    hit = client.post("/chat", json=_chat_payload(paraphrase_query, session_id="threshold-lab"))
    assert hit.status_code == 200
    assert hit.json()["result"]["source"] == "cache"


def test_llm_requires_openai_key_without_fallback(monkeypatch):
    from backend.app import llm as llm_module

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(llm_module.settings, "openai_api_key", "")
    monkeypatch.setattr(LLMClient, "_read_key_from_env_file", staticmethod(lambda: ""))

    try:
        svc = DemoService(llm=LLMClient())
        svc.cache.clear()
        req = DemoRequest(
            prompt="What is PTO?",
            user_id="student-fallback",
            session_id="lab-fallback",
            cache_enabled=True,
            cache_scope=CacheScope.GLOBAL,
        )
        svc.chat(req)
    except RuntimeError as exc:
        msg = str(exc)
        assert ("No LLM provider is configured" in msg) or ("OPENAI_API_KEY is required" in msg)
    else:
        raise AssertionError("Expected RuntimeError when OPENAI_API_KEY is missing")
