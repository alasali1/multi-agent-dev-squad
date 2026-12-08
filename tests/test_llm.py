"""Offline tests for the Anthropic adapter, using a mock HTTP transport."""

from __future__ import annotations

import json

import anthropic
import httpx2
import pytest

from src.llm import SERVER_SIDE_FALLBACK_BETA, AnthropicStructuredLLM, LLMError
from src.schemas import ReviewDraft


def _make_llm(stop_reason: str = "end_turn", **kwargs):
    captured: dict = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["body"] = json.loads(request.content)
        captured["headers"] = dict(request.headers)
        content = [{"type": "text", "text": json.dumps({"review_feedback": ["fix it"]})}]
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": content,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return AnthropicStructuredLLM(client, **kwargs), captured


def test_parses_structured_output_and_sends_expected_request():
    llm, captured = _make_llm()

    result = llm.generate(system="sys", prompt="hello", output_type=ReviewDraft, effort="high")

    assert result == ReviewDraft(review_feedback=["fix it"])
    body = captured["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "high"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["messages"] == [{"role": "user", "content": "hello"}]  # single stateless turn
    assert body["fallbacks"] == "default"
    assert SERVER_SIDE_FALLBACK_BETA in captured["headers"]["anthropic-beta"]


def test_fallbacks_can_be_disabled():
    llm, captured = _make_llm(enable_fallbacks=False)
    llm.generate(system="s", prompt="p", output_type=ReviewDraft, effort="low")
    assert "fallbacks" not in captured["body"]
    assert "anthropic-beta" not in captured["headers"]


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_unusable_stop_reasons_raise(stop_reason):
    llm, _ = _make_llm(stop_reason=stop_reason)
    with pytest.raises(LLMError):
        llm.generate(system="s", prompt="p", output_type=ReviewDraft, effort="low")
