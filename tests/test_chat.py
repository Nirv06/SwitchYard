"""The endpoint itself, driven through the mock provider."""

import json
import logging

import pytest
from fastapi.testclient import TestClient

from app.errors import GatewayError
from app.main import app
from app.providers.mock import MockProvider

client = TestClient(app, raise_server_exceptions=False)
BODY = {"model": "mock", "messages": [{"role": "user", "content": "say hello"}]}


@pytest.fixture
def use_mock():
    def install(**kwargs) -> MockProvider:
        provider = MockProvider(**kwargs)
        app.state.providers = {"mock": provider}
        return provider

    install()
    return install


@pytest.fixture
def calls(caplog):
    """The call records written so far."""
    caplog.set_level(logging.INFO, logger="switchyard.calls")
    return lambda: [
        json.loads(r.getMessage()) for r in caplog.records if r.name == "switchyard.calls"
    ]


def events(response) -> list[str]:
    return [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]


def post(**extra):
    return client.post("/v1/chat/completions", json=BODY | extra)


def test_non_streaming(use_mock, calls) -> None:
    response = post()

    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "chat.completion"
    assert data["model"] == "mock"
    assert data["choices"][0]["message"]["content"] == "Hello from the mock provider."
    [record] = calls()
    assert record["request_id"] == response.headers["x-request-id"]
    assert record["provider"] == "mock"
    assert (record["prompt_tokens"], record["completion_tokens"]) == (2, 5)
    assert record["latency_ms"] > 0
    assert record["ttft_ms"] is None


def test_streaming(use_mock, calls) -> None:
    use_mock(delay_s=0.02)
    response = post(stream=True)

    assert response.headers["content-type"].startswith("text/event-stream")
    *chunks, last = events(response)
    assert last == "[DONE]"
    chunks = [json.loads(c) for c in chunks]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == "Hello from the mock provider."
    assert all("usage" not in c for c in chunks)  # not asked for, so not sent
    [record] = calls()
    assert record["completion_tokens"] == 5  # but still recorded
    assert 0 < record["ttft_ms"] < record["latency_ms"]


def test_streaming_with_usage(use_mock) -> None:
    response = post(stream=True, stream_options={"include_usage": True})

    usage_chunk = json.loads(events(response)[-2])
    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"]["total_tokens"] == 7


@pytest.mark.parametrize("stream", [False, True])
def test_error_before_first_chunk_keeps_its_status(use_mock, calls, stream) -> None:
    error = GatewayError(429, "rate_limit_error", "upstream_rate_limited", "slow", retry_after="7")
    use_mock(error=error)
    response = post(stream=stream)

    assert response.status_code == 429
    assert response.headers["retry-after"] == "7"
    assert response.json() == {
        "error": {
            "message": "slow",
            "type": "rate_limit_error",
            "param": None,
            "code": "upstream_rate_limited",
        }
    }
    [record] = calls()
    assert (record["status"], record["error_code"]) == (429, "upstream_rate_limited")


def test_error_mid_stream_is_sent_in_the_stream(use_mock, calls) -> None:
    use_mock(error=GatewayError(502, "upstream_error", "upstream_error", "died"), fail_after=2)
    response = post(stream=True)

    assert response.status_code == 200
    assert json.loads(events(response)[-1])["error"]["message"] == "died"
    assert "[DONE]" not in response.text
    [record] = calls()
    assert record["status"] == 502


@pytest.mark.parametrize("stream", [False, True])
def test_unexpected_error_hides_details(use_mock, calls, stream) -> None:
    use_mock(error=RuntimeError("secret detail"))
    response = post(stream=stream)

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "secret" not in response.text
    [record] = calls()
    assert record["status"] == 500


def test_unknown_model(use_mock) -> None:
    response = post(model="gpt-99")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


@pytest.mark.parametrize(
    ("extra", "param"), [({"messages": []}, "messages"), ({"max_tokens": 0}, "max_tokens")]
)
def test_invalid_request_uses_the_same_error_format(use_mock, extra, param) -> None:
    response = post(**extra)

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"] == param


def test_unknown_path_uses_the_same_error_format() -> None:
    assert client.get("/nope").json()["error"]["type"] == "invalid_request_error"


def test_client_disconnect_closes_upstream(use_mock, calls) -> None:
    """Call the app directly over ASGI, hanging up as soon as text arrives."""
    import anyio

    provider = use_mock(delay_s=0.01, words=("a",) * 1000)

    async def run() -> None:
        hang_up = anyio.Event()
        request = [{"type": "http.request", "body": json.dumps(BODY | {"stream": True}).encode()}]

        async def receive():
            if request:
                return request.pop()
            await hang_up.wait()
            return {"type": "http.disconnect"}

        async def send(message) -> None:
            if b'"content":"a"' in message.get("body", b""):
                hang_up.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        }
        with anyio.fail_after(5):
            await app(scope, receive, send)

    anyio.run(run)
    assert provider.closed
    [record] = calls()
    assert (record["status"], record["error_code"]) == (499, "client_disconnected")
