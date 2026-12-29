"""Gemini's own API uses a different shape, so this adapter translates both ways."""

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

import httpx2

from app.errors import GatewayError, bad_request, from_upstream_status, upstream_error
from app.providers.base import HTTPProvider, error_object
from app.schemas import ChatRequest, Message

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

# Extra OpenAI fields that don't change the answer, so they are safe to ignore.
# Any other field we can't translate is rejected instead of silently dropped.
IGNORED_FIELDS = {"user", "metadata", "store"}


class GeminiProvider(HTTPProvider):
    name = "gemini"

    def auth_headers(self, api_key: str) -> dict[str, str]:
        return {"x-goog-api-key": api_key}

    def error_from(self, response: httpx2.Response) -> GatewayError:
        error = error_object(response)
        details = [d for d in error.get("details") or [] if isinstance(d, dict)]
        status = response.status_code
        # Gemini reports a bad API key as 400, which would look like the caller's fault.
        if any(d.get("reason") == "API_KEY_INVALID" for d in details):
            status = 401
        # Gemini puts the wait time in the body as e.g. "37s" or "36.5s".
        delay = next((d["retryDelay"] for d in details if d.get("retryDelay")), None)
        retry_after = response.headers.get("retry-after") or _whole_seconds(delay)
        return from_upstream_status(
            self.name, status, error.get("message") or "request rejected", retry_after
        )

    async def complete(self, request: ChatRequest, model: str) -> dict[str, Any]:
        data = await self.post_json(f"{BASE_URL}/{model}:generateContent", to_gemini(request))
        _raise_if_blocked(data)
        text, finish_reason = _read_candidate(data)
        if finish_reason is None:
            raise upstream_error("gemini returned no answer.")
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": to_openai_usage(data.get("usageMetadata") or {}),
        }

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[dict[str, Any]]:
        base = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
        }

        def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
            choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
            return base | {"choices": [choice]}

        url = f"{BASE_URL}/{model}:streamGenerateContent?alt=sse"
        started = False
        finish_reason = None
        usage: dict[str, Any] = {}
        async with aclosing(self.post_sse(url, to_gemini(request))) as events:
            async for event in events:
                data = self.parse(event)
                if data.get("error"):
                    raise upstream_error(
                        "gemini stopped the stream early.", "upstream_stream_failed"
                    )
                _raise_if_blocked(data)
                usage = data.get("usageMetadata") or usage  # running total; the last one wins
                text, reason = _read_candidate(data)
                finish_reason = reason or finish_reason
                if not started:
                    started = True
                    yield chunk({"role": "assistant", "content": ""})
                if text:
                    yield chunk({"content": text})
        if finish_reason is None:
            raise upstream_error("gemini closed the stream early.", "upstream_stream_failed")
        yield chunk({}, finish_reason)
        yield base | {"choices": [], "usage": to_openai_usage(usage)}


def to_gemini(request: ChatRequest) -> dict[str, Any]:
    for field, value in (request.model_extra or {}).items():
        if value is not None and field not in IGNORED_FIELDS and (field, value) != ("n", 1):
            raise bad_request(
                "unsupported_parameter",
                f"'{field}' is not supported for Gemini models yet.",
                field,
            )

    system: list[dict[str, str]] = []
    contents: list[dict[str, Any]] = []
    for message in request.messages:
        parts = _to_parts(message)
        if message.role in ("system", "developer"):
            system += parts
        else:
            role = "model" if message.role == "assistant" else "user"
            contents.append({"role": role, "parts": parts})
    if not contents:
        raise bad_request(
            "invalid_messages", "Gemini models need at least one user message.", "messages"
        )

    stop = [request.stop] if isinstance(request.stop, str) else request.stop
    config = {
        "temperature": request.temperature,
        "topP": request.top_p,
        "maxOutputTokens": request.output_limit,
        "stopSequences": stop,
    }
    payload: dict[str, Any] = {"contents": contents}
    if system:
        payload["systemInstruction"] = {"parts": system}
    if config := {k: v for k, v in config.items() if v is not None}:
        payload["generationConfig"] = config
    return payload


def _to_parts(message: Message) -> list[dict[str, str]]:
    if message.role == "tool" or (message.model_extra or {}).get("tool_calls"):
        raise bad_request(
            "unsupported_parameter", "Tool calls are not supported for Gemini models yet.", "tools"
        )
    if isinstance(message.content, str):
        return [{"text": message.content}]
    parts = message.content or []
    if not parts or any(
        p.get("type") != "text" or not isinstance(p.get("text"), str) for p in parts
    ):
        raise bad_request(
            "unsupported_content", "Gemini models only accept text messages for now.", "messages"
        )
    return [{"text": p["text"]} for p in parts]


def to_openai_usage(usage: dict[str, Any]) -> dict[str, Any]:
    prompt = usage.get("promptTokenCount", 0)
    thoughts = usage.get("thoughtsTokenCount", 0)
    # Gemini counts hidden thinking separately; OpenAI includes it in completion_tokens.
    completion = usage.get("candidatesTokenCount", 0) + thoughts
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "completion_tokens_details": {"reasoning_tokens": thoughts},
    }


def _read_candidate(data: dict[str, Any]) -> tuple[str, str | None]:
    candidate = (data.get("candidates") or [{}])[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    reason = candidate.get("finishReason")
    if reason is None:
        return text, None
    # Every other reason (SAFETY, RECITATION, ...) means Gemini cut the answer short.
    return text, {"STOP": "stop", "MAX_TOKENS": "length"}.get(reason, "content_filter")


def _raise_if_blocked(data: dict[str, Any]) -> None:
    reason = (data.get("promptFeedback") or {}).get("blockReason")
    if reason:
        raise bad_request(
            "content_filter", f"Gemini blocked this prompt (reason: {reason}).", "messages"
        )


def _whole_seconds(delay: str | None) -> str | None:
    """'36.5s' -> '37': Retry-After must be a whole number, and rounding down is too early."""
    try:
        seconds = float(delay.removesuffix("s")) if delay else None
    except ValueError:
        return None
    return None if seconds is None else str(int(-(-seconds // 1)))
