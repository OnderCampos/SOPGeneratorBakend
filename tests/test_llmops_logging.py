import io
from pathlib import Path
import sys
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.request_context import reset_request_context, set_request_context
from app.services.llmops_logging import LLMOpsLogger
from app.swarm.azure_swarm_adapter import AzureSwarmClient, SwarmMessage


class _FakeResponse:
    def __init__(self):
        self.content = "respuesta final"
        self.tool_calls = []
        self.usage_metadata = {
            "input_tokens": 12,
            "output_tokens": 7,
            "total_tokens": 19,
        }
        self.response_metadata = {"from_cache": True}


class _FakeChatModel:
    def invoke(self, messages):
        self.messages = messages
        return _FakeResponse()


def test_llmops_logger_builds_payload_with_context_and_model() -> None:
    llmops_logger = LLMOpsLogger(
        endpoint="https://example.test/logs",
        api_key="secret",
        default_email="fallback@example.com",
    )
    response_message = SwarmMessage(
        content="respuesta final",
        usage_metadata={
            "input_tokens": 12,
            "output_tokens": 7,
            "total_tokens": 19,
        },
        response_metadata={"from_cache": True},
    )
    context_token = set_request_context(email="user@example.com", user_id="")

    try:
        payload = llmops_logger._build_payload(
            model="test-deployment",
            messages=[
                {"role": "system", "content": "system prompt"},
                {"role": "user", "content": "user prompt"},
            ],
            response_text=llmops_logger._serialize_response_message(response_message),
            usage_metadata=response_message.usage_metadata,
            response_metadata=response_message.response_metadata,
            latency_ms=842,
            status="success",
            additional_kwargs={},
        )
    finally:
        reset_request_context(context_token)

    assert payload["prompt"].startswith('["", [{"type": "text", "text": "SYSTEM: system prompt')
    assert payload["model"] == "test-deployment"
    assert payload["response"] == "respuesta final"
    assert payload["prompt_tokens"] == 12
    assert payload["completion_tokens"] == 7
    assert payload["total_tokens"] == 19
    assert payload["latency"] == 842
    assert isinstance(payload["createdAt"], dict)
    assert isinstance(payload["createdAt"]["seconds"], int)
    assert isinstance(payload["createdAt"]["nanoseconds"], int)
    assert payload["userID"] == ""
    assert payload["from_cache"] is True
    assert payload["status"] == "success"
    assert payload["email"] == "user@example.com"
    assert "additional_kwargs" not in payload


def test_azure_swarm_adapter_logs_each_completion(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _RecordingLogger:
        def log_completion(self, **kwargs):
            captured.update(kwargs)

    client = AzureSwarmClient(_FakeChatModel(), llmops_logger=_RecordingLogger())
    completion = client.chat.completions
    response = completion.create(
        model="test-deployment",
        messages=[{"role": "user", "content": "hola"}],
    )

    assert response.choices[0].message.content == "respuesta final"
    assert captured["model"] == "test-deployment"
    assert captured["messages"] == [{"role": "user", "content": "hola"}]
    assert captured["additional_kwargs"] == {}


def test_llmops_logger_logs_http_error_body(caplog, monkeypatch) -> None:
    llmops_logger = LLMOpsLogger(
        endpoint="https://example.test/logs",
        api_key="secret",
    )

    def _raise_http_error(*args, **kwargs):
        raise HTTPError(
            url="https://example.test/logs",
            code=400,
            msg="Bad Request",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"invalid payload"}'),
        )

    monkeypatch.setattr("app.services.llmops_logging.request.urlopen", _raise_http_error)

    with caplog.at_level("WARNING"):
        llmops_logger._post_payload({"response": "respuesta final"})

    assert 'status=400' in caplog.text
    assert 'reason=Bad Request' in caplog.text
    assert '{"error":"invalid payload"}' in caplog.text


def test_llmops_logger_swallow_dispatch_errors(caplog, monkeypatch) -> None:
    llmops_logger = LLMOpsLogger(
        endpoint="https://example.test/logs",
        api_key="secret",
    )
    response_message = SwarmMessage(
        content="respuesta final",
        usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        response_metadata={},
    )

    def _raise_dispatch_error(*args, **kwargs):
        raise RuntimeError("dispatch broke")

    monkeypatch.setattr(llmops_logger, "_send_async", _raise_dispatch_error)

    with caplog.at_level("WARNING"):
        llmops_logger.log_completion(
            model="test-deployment",
            messages=[{"role": "user", "content": "hola"}],
            response_message=response_message,
            latency_ms=10,
            additional_kwargs={},
        )

    assert "LLMOps completion logging skipped" in caplog.text
    assert "dispatch broke" in caplog.text
