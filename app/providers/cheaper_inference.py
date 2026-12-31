"""Cheaper Inference Chat Completions with the gateway's model choice pinned."""

from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

import httpx2

from app.errors import GatewayError, from_upstream_status, upstream_error
from app.providers.base import HTTPProvider
from app.schemas import ChatRequest

URL = "https://api.cheaperinference.com/v1/chat/completions"


def _strip_billing(data: dict[str, Any]) -> None:
    # The gateway owns the wallet. Callers still need their token counts.
    data.pop("billing", None)
    usage = data.get("usage")
    if usage is not None:
        if not isinstance(usage, dict):
            raise upstream_error("Cheaper Inference sent invalid usage.")
        usage.pop("cost", None)


class CheaperInferenceProvider(HTTPProvider):
    name = "cheaper-inference"

    def auth_headers(self, api_key: str) -> dict[str, str]:
        return {"authorization": f"Bearer {api_key}", "x-ci-model-lock": "1"}

    def error_from(self, response: httpx2.Response) -> GatewayError:
        return from_upstream_status(
            self.name, response.status_code, "request rejected", response.headers.get("retry-after")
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
        result = await self.post_json(URL, self._payload(request, model))
        if result.get("error") or not result.get("choices"):
            raise upstream_error(f"{self.name} failed to complete the request.")
        _strip_billing(result)
        return result

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[dict[str, Any]]:
        payload = self._payload(request, model) | {
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        saw_usage = False
        async with aclosing(self.post_sse(URL, payload)) as events:
            async for data in events:
                if data == "[DONE]":
                    if not saw_usage:
                        raise upstream_error(
                            f"{self.name} sent no token counts.", "upstream_stream_failed"
                        )
                    return
                chunk = self.parse(data)
                if chunk.get("error"):
                    raise upstream_error(
                        f"{self.name} stopped the stream.", "upstream_stream_failed"
                    )
                _strip_billing(chunk)
                if usage := chunk.get("usage"):
                    saw_usage = all(
                        isinstance(usage.get(key), int) and usage[key] >= 0
                        for key in ("prompt_tokens", "completion_tokens")
                    )
                yield chunk
        raise upstream_error(f"{self.name} closed the stream early.", "upstream_stream_failed")
