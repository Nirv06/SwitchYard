"""Groq already speaks OpenAI format, so this adapter mostly passes data through."""

from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

import httpx2

from app.errors import GatewayError, from_upstream_status, upstream_error
from app.providers.base import HTTPProvider, error_object
from app.schemas import ChatRequest

URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqProvider(HTTPProvider):
    name = "groq"

    def auth_headers(self, api_key: str) -> dict[str, str]:
        return {"authorization": f"Bearer {api_key}"}

    def error_from(self, response: httpx2.Response) -> GatewayError:
        message = error_object(response).get("message") or "request rejected"
        return from_upstream_status(
            self.name, response.status_code, message, response.headers.get("retry-after")
        )

    def _payload(self, request: ChatRequest, model: str) -> dict[str, Any]:
        payload = request.model_dump(
            exclude_unset=True, exclude={"max_tokens", "stream", "stream_options"}
        )
        payload["model"] = model
        if request.output_limit:
            payload["max_completion_tokens"] = request.output_limit
        return payload

    async def complete(self, request: ChatRequest, model: str) -> dict[str, Any]:
        return await self.post_json(URL, self._payload(request, model))

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[dict[str, Any]]:
        # Always ask for usage: the gateway records it even if the caller doesn't want it.
        payload = self._payload(request, model) | {
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        async with aclosing(self.post_sse(URL, payload)) as events:
            async for data in events:
                if data == "[DONE]":
                    return
                chunk = self.parse(data)
                groq_extra = chunk.get("x_groq") or {}
                if chunk.get("error") or groq_extra.get("error"):
                    raise upstream_error("groq stopped the stream early.", "upstream_stream_failed")
                if not chunk.get("usage") and groq_extra.get("usage"):
                    chunk["usage"] = groq_extra["usage"]
                yield chunk
        raise upstream_error("groq closed the stream early.", "upstream_stream_failed")
