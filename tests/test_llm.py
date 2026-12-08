from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.llm import generate


def _ok(**kw):
    base = dict(output_text="Example answer", status="completed", model="test-model",
                usage=SimpleNamespace(input_tokens=20, output_tokens=10))
    base.update(kw)
    return SimpleNamespace(**base)


def test_empty_question():
    client = Mock()
    with pytest.raises(ValueError):
        generate("  ", client=client)
    client.responses.create.assert_not_called()


def test_model_response(monkeypatch):
    monkeypatch.setenv("AI_DEFAULT_MODEL", "test-model")
    monkeypatch.setenv("AI_MAX_OUTPUT_TOKENS", "1200")
    client = Mock()
    client.responses.create.return_value = _ok()
    result = generate("Example question", client=client)
    assert result["text"] == "Example answer"
    assert result["input_tokens"] == 20 and result["output_tokens"] == 10
    assert result["status"] == "completed"
    assert result["latency_seconds"] >= 0
    assert client.responses.create.call_args.kwargs["store"] is False


def test_missing_usage(monkeypatch):
    monkeypatch.setenv("AI_DEFAULT_MODEL", "test-model")
    client = Mock()
    client.responses.create.return_value = _ok(output_text="", status="incomplete", usage=None)
    result = generate("Example", client=client)
    assert result["status"] == "incomplete"
    assert result["input_tokens"] is None
    assert result["text"] == ""


def test_missing_model_config(monkeypatch):
    monkeypatch.delenv("AI_DEFAULT_MODEL", raising=False)
    client = Mock()
    with pytest.raises(ValueError):
        generate("Example", client=client)
    client.responses.create.assert_not_called()


def test_missing_api_key(monkeypatch):
    monkeypatch.setenv("AI_DEFAULT_MODEL", "test-model")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError):
        generate("Example")


def test_input_limits(monkeypatch):
    monkeypatch.setenv("AI_DEFAULT_MODEL", "test-model")
    client = Mock()
    with pytest.raises(ValueError):
        generate("x" * 8001, client=client)
    with pytest.raises(ValueError):
        generate("ok", "y" * 4001, client=client)
    client.responses.create.assert_not_called()


def test_provider_failure_propagates(monkeypatch):
    monkeypatch.setenv("AI_DEFAULT_MODEL", "test-model")
    client = Mock()
    client.responses.create.side_effect = RuntimeError("simulated failure")
    with pytest.raises(RuntimeError):
        generate("Example", client=client)


# --- E10: mocked provider failures (no billed calls) -------------------------
import httpx2 as httpx  # the installed openai SDK depends on httpx2
from openai import APITimeoutError, AuthenticationError, RateLimitError

from app.llm import safe_error_message

_REQ = httpx.Request("POST", "https://api.example.invalid/v1/responses")


def _status_err(cls, code):
    return cls("sk-SECRET-should-not-leak", response=httpx.Response(code, request=_REQ), body=None)


@pytest.mark.parametrize(
    "exc",
    [
        _status_err(AuthenticationError, 401),
        _status_err(RateLimitError, 429),
        APITimeoutError(request=_REQ),
    ],
)
def test_safe_error_messages_do_not_leak(exc):
    msg = safe_error_message(exc)
    assert "sk-SECRET" not in msg and "api.example" not in msg
    assert msg


def test_safe_error_message_distinguishes_types():
    assert "Authentication" in safe_error_message(_status_err(AuthenticationError, 401))
    assert "quota" in safe_error_message(_status_err(RateLimitError, 429))
    assert "timed out" in safe_error_message(APITimeoutError(request=_REQ))
    assert "Invalid input" in safe_error_message(ValueError("x"))
