from types import SimpleNamespace

from backend.app.llm import LLMClient


class _Result:
    def __init__(self, usage):
        self.usage = usage


def test_usage_from_result_supports_pydantic_ai_token_names():
    result = _Result(SimpleNamespace(input_tokens=321, output_tokens=79))
    usage = LLMClient._usage_from_result(result)
    assert usage.prompt_tokens == 321
    assert usage.completion_tokens == 79
    assert usage.total_tokens == 400


def test_usage_from_result_supports_openai_token_names():
    result = _Result(SimpleNamespace(prompt_tokens=210, completion_tokens=90))
    usage = LLMClient._usage_from_result(result)
    assert usage.prompt_tokens == 210
    assert usage.completion_tokens == 90
    assert usage.total_tokens == 300


def test_usage_from_result_supports_dict_usage():
    result = _Result({"input_tokens": 30, "output_tokens": 12})
    usage = LLMClient._usage_from_result(result)
    assert usage.prompt_tokens == 30
    assert usage.completion_tokens == 12
    assert usage.total_tokens == 42

def test_storage_decision_is_none_when_no_tool_called():
    client = LLMClient()
    decision = client._ensure_storage_decision(
        called_tools=set(),
        query="How many vacation days do I get?",
    )
    assert decision == "none"


def test_extract_skip_reason_strips_tag_and_returns_reason():
    text = (
        "Employees in EMEA receive 25 vacation days.\n"
        "<storage_skip_reason>Response includes uncertain caveats and should not be reused globally.</storage_skip_reason>"
    )
    cleaned, reason = LLMClient._extract_skip_reason(text)
    assert cleaned == "Employees in EMEA receive 25 vacation days."
    assert reason == "Response includes uncertain caveats and should not be reused globally."
