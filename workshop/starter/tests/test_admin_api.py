from fastapi.testclient import TestClient

from backend.app.llm import LLMResponse
from backend.app.main import app, service
from backend.app.models import TokenUsage


client = TestClient(app)


class FakeLLM:
    def generate(self, prompt: str) -> LLMResponse:
        return LLMResponse(
            text=f"answer::{prompt}",
            usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )


def test_admin_seed_and_faq_endpoints():
    service.llm = FakeLLM()
    seed = client.post("/admin/cache/seed-faq")
    assert seed.status_code == 200
    seed_payload = seed.json()
    assert seed_payload["total_faq_entries"] >= 5
    assert seed_payload["inserted"] >= 0

    entries = client.get("/admin/cache/entries?limit=10")
    assert entries.status_code == 200
    entries_payload = entries.json()
    assert entries_payload["total"] >= seed_payload["inserted"]
    assert len(entries_payload["items"]) > 0

    faqs = client.get("/admin/faqs")
    assert faqs.status_code == 200
    payload = faqs.json()
    assert isinstance(payload, list)
    assert len(payload) >= 5


def test_removed_legacy_script_and_warmup_endpoints_return_404():
    assert client.get("/script/next").status_code == 404
    assert client.post("/admin/warm-cache").status_code == 404
    assert client.get("/admin/warmup-status").status_code == 404


def test_cache_threshold_endpoints():
    get_res = client.get("/admin/cache-threshold")
    assert get_res.status_code == 200
    original = get_res.json()["similarity_threshold"]

    set_res = client.post("/admin/cache-threshold", json={"similarity_threshold": 0.96})
    assert set_res.status_code == 200
    assert set_res.json()["similarity_threshold"] == 0.96

    restore = client.post("/admin/cache-threshold", json={"similarity_threshold": original})
    assert restore.status_code == 200


def test_live_writeback_policy_endpoints():
    get_res = client.get("/admin/cache/live-writeback")
    assert get_res.status_code == 200

    set_off = client.post("/admin/cache/live-writeback", json={"enabled": False})
    assert set_off.status_code == 200
    assert set_off.json()["enabled"] is False

    set_on = client.post("/admin/cache/live-writeback", json={"enabled": True})
    assert set_on.status_code == 200
    assert set_on.json()["enabled"] is True


def test_cache_similarity_endpoint():
    res = client.post(
        "/admin/cache/similarity",
        json={
            "phrase_a": "how many vacation days do i get",
            "phrase_b": "how many days off do i get",
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert 0.0 <= payload["similarity"] <= 1.0
    assert payload["method"] in {"openai_embedding_cosine", "embedding_unavailable", "embedding_error"}
    assert isinstance(payload.get("embedding_model"), str)


def test_cache_similarity_models_endpoint():
    res = client.get("/admin/cache/similarity/models")
    assert res.status_code == 200
    payload = res.json()
    assert isinstance(payload["models"], list)
    assert len(payload["models"]) >= 3
    assert isinstance(payload["default_model"], str)


def test_cache_similarity_endpoint_accepts_model_override():
    res = client.post(
        "/admin/cache/similarity",
        json={
            "phrase_a": "vacation days",
            "phrase_b": "days off",
            "embedding_model": "text-embedding-3-small",
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["embedding_model"] == "text-embedding-3-small"


def test_removed_candidate_endpoints_return_404():
    assert client.get("/admin/candidates").status_code == 404
    assert client.post("/admin/candidates/cand-123/promote").status_code == 404


def test_rag_endpoints_and_workshop_reset():
    status = client.get("/admin/rag/status")
    assert status.status_code == 200
    assert "enabled" in status.json()

    toggle_on = client.post("/admin/rag/config", json={"enabled": True})
    assert toggle_on.status_code == 200
    assert toggle_on.json()["enabled"] is True

    reindex = client.post("/admin/rag/reindex")
    assert reindex.status_code == 200
    assert "indexed_chunks" in reindex.json()

    toggle_off = client.post("/admin/rag/config", json={"enabled": False})
    assert toggle_off.status_code == 200
    assert toggle_off.json()["enabled"] is False

    reset = client.post("/admin/workshop/reset?reseed=true")
    assert reset.status_code == 200
    payload = reset.json()
    assert payload["reseeded"] is True
    assert payload["seeded_inserted"] >= 0
