from fastapi.testclient import TestClient

from backend.app.llm import LLMResponse
from backend.app.main import app, service
from backend.app.models import TokenUsage


client = TestClient(app)


class FakeLLM:
    def generate(self, prompt: str) -> LLMResponse:
        return LLMResponse(
            text=f"answer::{prompt}",
            usage=TokenUsage(prompt_tokens=40, completion_tokens=20, total_tokens=60),
        )


def test_chat_stream_emits_stage_and_final_events():
    service.llm = FakeLLM()
    client.post('/admin/workshop/reset?reseed=false')

    response = client.post(
        '/chat/stream',
        json={
            'prompt': 'Define PTO in one sentence.',
            'user_id': 'user-stream',
            'session_id': 'session-stream',
            'cache_enabled': True,
            'cache_scope': 'global',
        },
    )

    assert response.status_code == 200
    body = response.text
    assert '"type": "stage"' in body
    assert '"stage": "cache_lookup"' in body
    assert '"type": "final"' in body
