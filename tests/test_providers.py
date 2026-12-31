"""Provider adapters, against canned HTTP responses instead of the real APIs."""

import asyncio
import json

import httpx2
import pytest

from app.config import Settings
from app.errors import GatewayError
from app.main import build_providers
from app.providers.cheaper_inference import CheaperInferenceProvider
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.registry import resolve
from app.schemas import ChatRequest


class Upstream:
    """A fake upstream: replies with `reply` and remembers the last request."""

    def __init__(self, reply: httpx2.Response | Exception) -> None:
        self.reply = reply

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.request = request
        self.sent = json.loads(request.content)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def request(**extra) -> ChatRequest:
    return ChatRequest(
        **({"model": "public-name", "messages": [{"role": "user", "content": "hi"}]} | extra)
    )


def call(cls, upstream: Upstream, req: ChatRequest, *, stream: bool = False, key="k"):
    async def run():
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(upstream)) as client:
            provider = cls(client, key)
            if stream:
                return [chunk async for chunk in provider.stream(req, "real-name")]
            return await provider.complete(req, "real-name")

    return asyncio.run(run())


def sse(*events: dict | str, separator: str = "\n\n") -> httpx2.Response:
    lines = [e if isinstance(e, str) else json.dumps(e, ensure_ascii=False) for e in events]
    return httpx2.Response(200, content="".join(f"data: {x}{separator}" for x in lines).encode())


def text_of(chunks) -> str:
    return "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])


# --- Groq ---


def test_groq_forwards_request_and_returns_response() -> None:
    upstream = Upstream(httpx2.Response(200, json={"id": "x", "choices": []}))
    result = call(GroqProvider, upstream, request(max_tokens=5, seed=1))

    assert result["id"] == "x"
    assert upstream.request.headers["authorization"] == "Bearer k"
    assert upstream.sent == {
        "model": "real-name",
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 5,
        "seed": 1,
    }


def test_groq_stream_always_asks_for_usage() -> None:
    delta = {"choices": [{"index": 0, "delta": {"content": "hi"}}]}
    usage = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    upstream = Upstream(sse(delta, {"choices": [], "x_groq": {"usage": usage}}, "[DONE]"))
    chunks = call(GroqProvider, upstream, request(stream=True), stream=True)

    assert upstream.sent["stream"] is True
    assert upstream.sent["stream_options"] == {"include_usage": True}
    assert text_of(chunks) == "hi"
    assert chunks[-1]["usage"] == usage


def test_stream_keeps_unicode_line_separator_inside_text() -> None:
    delta = {"choices": [{"index": 0, "delta": {"content": "a\u2028b 你好"}}]}
    chunks = call(
        GroqProvider, Upstream(sse(delta, "[DONE]", separator="\r\n\r\n")), request(), stream=True
    )

    assert text_of(chunks) == "a\u2028b 你好"


@pytest.mark.parametrize(
    "events",
    [
        [{"choices": []}],  # no [DONE]
        [{"choices": [], "x_groq": {"error": "over capacity"}}, "[DONE]"],
        [{"error": {"message": "boom"}}],
    ],
)
def test_groq_cut_off_stream_is_an_error(events) -> None:
    with pytest.raises(GatewayError) as caught:
        call(GroqProvider, Upstream(sse(*events)), request(), stream=True)
    assert caught.value.code == "upstream_stream_failed"


# --- Cheaper Inference ---


@pytest.mark.parametrize("enabled, key", [("1", None), ("1", "   "), ("", "dedicated")])
def test_cheaper_inference_requires_opt_in_and_its_own_key(monkeypatch, enabled, key) -> None:
    monkeypatch.setenv("ENABLE_CHEAPER_INFERENCE", enabled)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    monkeypatch.delenv("CHEAPER_INFERENCE_API_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("CHEAPER_INFERENCE_API_KEY", key)

    async def run() -> None:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(pytest.fail)) as client:
            providers = build_providers(Settings.from_env(), client)
            assert resolve("gpt-oss-20b", providers) == (providers["groq"], "openai/gpt-oss-20b")
            with pytest.raises(GatewayError) as caught:
                resolve("cheaper-inference/gpt-4.1-mini", providers)
            assert caught.value.code == "model_not_found"

    asyncio.run(run())


def test_cheaper_inference_only_routes_the_qualified_model(monkeypatch) -> None:
    monkeypatch.setenv("ENABLE_CHEAPER_INFERENCE", "1")
    monkeypatch.setenv("CHEAPER_INFERENCE_API_KEY", " dedicated ")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    choices = [{"message": {"role": "assistant", "content": "hello"}}]
    usage = {"prompt_tokens": 2, "completion_tokens": 1}
    reply = {
        "choices": choices,
        "billing": {"billed_cost_usd": "0.01"},
        "usage": usage | {"cost": 0.01},
    }
    upstream = Upstream(httpx2.Response(200, json=reply))

    async def run() -> None:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(upstream)) as client:
            providers = build_providers(Settings.from_env(), client)
            with pytest.raises(GatewayError):
                resolve("gpt-4.1-mini", providers)
            name = "cheaper-inference/gpt-4.1-mini"
            provider, model = resolve(name, providers)
            result = await provider.complete(request(model=name, max_tokens=12), model)
            assert result == {"choices": choices, "usage": usage}

    asyncio.run(run())
    assert str(upstream.request.url) == "https://api.cheaperinference.com/v1/chat/completions"
    assert upstream.request.headers["authorization"] == "Bearer dedicated"
    assert upstream.request.headers["x-ci-model-lock"] == "1"
    assert upstream.sent == {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 12,
    }


@pytest.mark.parametrize("status", [200, 400])
def test_cheaper_inference_does_not_echo_provider_errors(status) -> None:
    reply = httpx2.Response(status, json={"error": {"message": "private"}})
    with pytest.raises(GatewayError) as caught:
        call(CheaperInferenceProvider, Upstream(reply), request())
    assert "private" not in str(caught.value)


def test_cheaper_inference_rejects_an_empty_completion() -> None:
    with pytest.raises(GatewayError) as caught:
        upstream = Upstream(httpx2.Response(200, json={"choices": []}))
        call(CheaperInferenceProvider, upstream, request())
    assert caught.value.status == 502


def test_cheaper_inference_stream_includes_usage() -> None:
    delta = {"choices": [{"delta": {"content": "hi"}}]}
    usage = {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2}}
    with_cost = {"choices": [], "usage": usage["usage"] | {"cost": 0.01}}
    upstream = Upstream(sse(delta, with_cost, "[DONE]"))
    chunks = call(CheaperInferenceProvider, upstream, request(stream=True), stream=True)
    assert chunks == [delta, usage]
    assert upstream.sent["stream"] is True
    assert upstream.sent["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize(
    "events",
    [
        [{"choices": []}],
        [{"error": {"message": "private"}}],
        [{"choices": [{"delta": {"content": "partial"}}]}, "[DONE]"],
        [{"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": None}}, "[DONE]"],
    ],
)
def test_cheaper_inference_stream_failure(events) -> None:
    with pytest.raises(GatewayError) as caught:
        call(CheaperInferenceProvider, Upstream(sse(*events)), request(), stream=True)
    assert caught.value.code == "upstream_stream_failed"
    assert "private" not in str(caught.value)


# --- Gemini ---


def gemini_event(text: str, finish: str | None = None, **usage) -> dict:
    candidate = {"content": {"role": "model", "parts": [{"text": text}]}}
    if finish:
        candidate["finishReason"] = finish
    return {"candidates": [candidate], "usageMetadata": usage}


def test_gemini_translates_request() -> None:
    upstream = Upstream(httpx2.Response(200, json=gemini_event("ok", "STOP")))
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "bye"},
    ]
    call(GeminiProvider, upstream, request(messages=messages, temperature=0, stop="X", user="u"))

    assert upstream.request.url.path.endswith("/models/real-name:generateContent")
    assert upstream.request.headers["x-goog-api-key"] == "k"
    assert upstream.sent == {
        "systemInstruction": {"parts": [{"text": "be brief"}]},
        "contents": [
            {"role": "user", "parts": [{"text": "hi"}]},
            {"role": "model", "parts": [{"text": "hello"}]},
            {"role": "user", "parts": [{"text": "bye"}]},
        ],
        "generationConfig": {"temperature": 0, "stopSequences": ["X"]},
    }


def test_gemini_translates_response() -> None:
    reply = gemini_event(
        "answer", "MAX_TOKENS", promptTokenCount=4, candidatesTokenCount=2, thoughtsTokenCount=10
    )
    reply["candidates"][0]["content"]["parts"].insert(0, {"text": "hidden", "thought": True})
    result = call(GeminiProvider, Upstream(httpx2.Response(200, json=reply)), request())

    assert result["object"] == "chat.completion"
    assert result["choices"][0]["message"] == {"role": "assistant", "content": "answer"}
    assert result["choices"][0]["finish_reason"] == "length"
    # Thinking tokens are billed as output, so they count as completion tokens.
    assert result["usage"]["completion_tokens"] == 12
    assert result["usage"]["total_tokens"] == 16


def test_gemini_stream() -> None:
    upstream = Upstream(
        sse(
            gemini_event("Hel", promptTokenCount=3, candidatesTokenCount=1),
            gemini_event("lo", "STOP", promptTokenCount=3, candidatesTokenCount=2),
        )
    )
    chunks = call(GeminiProvider, upstream, request(), stream=True)

    assert upstream.request.url.params["alt"] == "sse"
    assert text_of(chunks) == "Hello"
    assert len({c["id"] for c in chunks}) == 1
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["usage"]["completion_tokens"] == 2  # last total, not the sum


def test_gemini_cut_off_stream_is_an_error() -> None:
    with pytest.raises(GatewayError) as caught:
        call(GeminiProvider, Upstream(sse(gemini_event("Hel"))), request(), stream=True)
    assert caught.value.code == "upstream_stream_failed"


def test_gemini_blocked_prompt() -> None:
    reply = httpx2.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
    with pytest.raises(GatewayError) as caught:
        call(GeminiProvider, Upstream(reply), request())
    assert (caught.value.status, caught.value.code) == (400, "content_filter")


@pytest.mark.parametrize(
    "extra",
    [
        {"tools": [{"type": "function"}]},
        {"response_format": {"type": "json_object"}},
        {"n": 2},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]},
        {"messages": [{"role": "system", "content": "only system"}]},
    ],
)
def test_gemini_rejects_what_it_cannot_translate(extra) -> None:
    with pytest.raises(GatewayError) as caught:
        call(GeminiProvider, Upstream(httpx2.Response(500)), request(**extra))
    assert caught.value.status == 400


def test_gemini_bad_key_and_retry_delay() -> None:
    bad_key = {"error": {"message": "bad key", "details": [{"reason": "API_KEY_INVALID"}]}}
    with pytest.raises(GatewayError) as caught:
        call(GeminiProvider, Upstream(httpx2.Response(400, json=bad_key)), request())
    assert (caught.value.status, caught.value.code) == (502, "upstream_auth_failed")

    limited = {"error": {"message": "quota", "details": [{"retryDelay": "36.5s"}]}}
    with pytest.raises(GatewayError) as caught:
        call(GeminiProvider, Upstream(httpx2.Response(429, json=limited)), request())
    assert (caught.value.status, caught.value.retry_after) == (429, "37")


# --- Hanging up ---


@pytest.mark.parametrize("cls", [GroqProvider, GeminiProvider, CheaperInferenceProvider])
def test_closing_a_stream_early_cancels_the_upstream_request(cls) -> None:
    event = gemini_event("hi") | {"choices": [{"index": 0, "delta": {"content": "hi"}}]}

    class EndlessBody(httpx2.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            while True:
                yield f"data: {json.dumps(event)}\n\n".encode()

        async def aclose(self) -> None:
            self.closed = True

    body = EndlessBody()

    async def run() -> None:
        upstream = Upstream(httpx2.Response(200, stream=body))
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(upstream)) as client:
            chunks = cls(client, "k").stream(request(), "real-name")
            await anext(chunks)
            assert not body.closed
            await chunks.aclose()
            assert body.closed

    asyncio.run(run())


# --- Errors look the same whichever provider they came from ---


@pytest.mark.parametrize("cls", [GroqProvider, GeminiProvider, CheaperInferenceProvider])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("reply", "status", "code"),
    [
        (httpx2.Response(400, json={"error": {"message": "x"}}), 400, "upstream_rejected_request"),
        (httpx2.Response(401), 502, "upstream_auth_failed"),
        (httpx2.Response(404), 502, "upstream_model_not_found"),
        (httpx2.Response(429, headers={"retry-after": "3"}), 429, "upstream_rate_limited"),
        (httpx2.Response(500, text="<html>"), 502, "upstream_error"),
        (httpx2.Response(503), 503, "upstream_unavailable"),
        (httpx2.ReadTimeout("slow"), 504, "upstream_timeout"),
        (httpx2.ConnectError("down"), 502, "upstream_unreachable"),
    ],
)
def test_upstream_errors(cls, stream, reply, status, code) -> None:
    with pytest.raises(GatewayError) as caught:
        call(cls, Upstream(reply), request(), stream=stream)
    assert (caught.value.status, caught.value.code) == (status, code)


@pytest.mark.parametrize("cls", [GroqProvider, GeminiProvider, CheaperInferenceProvider])
def test_missing_key(cls) -> None:
    with pytest.raises(GatewayError) as caught:
        call(cls, Upstream(httpx2.Response(200)), request(), key=None)
    assert (caught.value.status, caught.value.code) == (503, "provider_not_configured")
