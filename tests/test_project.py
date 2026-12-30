from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import gemini_common
import function_tools
import response_schema
import safety_settings
import sdk_setup
from gemini_common import GeminiAppError, TokenBudgetError, ValidationError


class FakeModels:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        item = next(self.responses)
        if isinstance(item, Exception):
            raise item
        return item


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


def response(text="ok", **kwargs):
    return SimpleNamespace(text=text, **kwargs)


def test_sdk_success_and_missing_key_failure(monkeypatch):
    client = FakeClient([response("hello")])
    assert sdk_setup.run("hello", client=client) == "hello"
    assert client.models.calls[0]["config"]["http_options"]["timeout"] > 0
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(gemini_common, "load_dotenv", lambda *_args, **_kwargs: None)
    with pytest.raises(GeminiAppError, match="GEMINI_API_KEY"):
        gemini_common.create_client()


def test_function_tool_loop_and_step_limit():
    call = SimpleNamespace(name="word_count", args={"text": "Gemini models work"})
    first = response(
        None,
        function_calls=[call],
        candidates=[SimpleNamespace(content="tool-call-content")],
    )
    second = response("There are 3 words.")
    client = FakeClient([first, second])
    assert "3 words" in function_tools.run("Count these words.", client=client)
    assert len(client.models.calls) == 2

    client = FakeClient(
        [response(None, function_calls=[call], candidates=[SimpleNamespace(content="call")])]
    )
    with patch.object(function_tools, "MAX_HOPS", 1):
        assert "Step limit reached" in function_tools.run("Count.", client=client, max_hops=1)


def test_function_tool_rejects_unknown_tool():
    call = SimpleNamespace(name="not_registered", args={})
    client = FakeClient(
        [response(None, function_calls=[call], candidates=[SimpleNamespace(content="call")])]
    )
    with pytest.raises(GeminiAppError, match="Unknown tool"):
        function_tools.run("Do this.", client=client)


def test_schema_success_and_quarantines_invalid_json():
    assert response_schema.parse_validated_json(
        '{"title":"T","summary":"S","tags":["x"]}'
    )["title"] == "T"
    with pytest.raises(ValidationError, match="quarantined"):
        response_schema.parse_validated_json('{"title":4}')


def test_multimodal_schema_validation():
    import multimodal

    result = multimodal.parse_image_fields(
        '{"description":"A cup","objects":["cup"],"visible_text":[]}'
    )
    assert result["objects"] == ["cup"]
    with pytest.raises(ValidationError):
        multimodal.parse_image_fields('{"description":"A cup"}')


def test_multimodal_sends_image_and_prompt(tmp_path):
    import multimodal

    image_path = tmp_path / "sample.jpg"
    image_path.write_bytes(b"test image bytes")
    client = FakeClient(
        [
            response(
                '{"description":"A cup","objects":["cup"],"visible_text":[]}'
            )
        ]
    )
    result = multimodal.run(image_path, prompt="Extract details.", client=client)
    assert result["description"] == "A cup"
    sent_parts = client.models.calls[0]["contents"]
    assert len(sent_parts) == 2
    assert sent_parts[0].text == "Extract details."


def test_safety_block_does_not_crash():
    blocked = response(
        None,
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="SAFETY"))],
    )
    result = safety_settings.run("prompt", client=FakeClient([blocked]))
    assert result["status"] == "blocked"


def test_safety_safe_response_returns_validated_text():
    result = safety_settings.run("prompt", client=FakeClient([response("safe answer")]))
    assert result == {"status": "ok", "text": "safe answer"}


def test_retry_timeout_and_token_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(gemini_common, "TRACE_DIR", tmp_path)
    client = FakeClient([TimeoutError("request timed out"), response("recovered")])
    result = gemini_common.generate(
        client,
        task="retry_test",
        model="test-model",
        contents="short",
        config={},
        input_text="short",
        max_tokens=20,
        timeout_seconds=1,
        max_retries=2,
        sleep=lambda _delay: None,
    )
    assert result.text == "recovered"
    events = [json.loads(line)["event"] for line in (tmp_path / "retry_test.jsonl").read_text().splitlines()]
    assert "timeout" in events and "retry" in events
    with pytest.raises(TokenBudgetError):
        gemini_common.check_token_budget("x" * 100, budget=1, task="retry_test")


def test_empty_model_text_is_quarantined(tmp_path, monkeypatch):
    monkeypatch.setattr(gemini_common, "TRACE_DIR", tmp_path)
    with pytest.raises(ValidationError):
        gemini_common.require_text(response("  "), "quarantine_test")
    record = json.loads((tmp_path / "quarantine_test.jsonl").read_text().splitlines()[0])
    assert record["event"] == "validation_quarantined"
