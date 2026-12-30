"""What every model provider looks like to the rest of the gateway.

Adapters speak OpenAI format outward: `complete` returns a chat.completion dict and
`stream` yields chat.completion.chunk dicts. Failures are raised as GatewayError.
"""

import json
from collections.abc import AsyncIterator
from typing import Any, Protocol

import httpx2

from app.errors import GatewayError, from_transport_error, upstream_error
from app.schemas import ChatRequest


class Provider(Protocol):
    name: str

    async def complete(self, request: ChatRequest, model: str) -> dict[str, Any]: ...

    def stream(self, request: ChatRequest, model: str) -> AsyncIterator[dict[str, Any]]:
        """Yield chunks. Must include token usage before finishing."""
        ...


async def sse_data(response: httpx2.Response) -> AsyncIterator[str]:
    """Yield the payload of each `data:` line of a server-sent event stream.

    Splits on newline bytes only. httpx's aiter_lines also splits on characters such
    as U+2028, which may appear unescaped inside JSON and would cut a chunk in half.
    """
    buffer = b""
    async for part in response.aiter_bytes():
        buffer += part
        *lines, buffer = buffer.split(b"\n")
        for line in lines:
            if line.startswith(b"data:"):
                yield line[5:].strip().decode()
    if buffer.startswith(b"data:"):
        yield buffer[5:].strip().decode()


class HTTPProvider:
    """Shared HTTP plumbing. Subclasses supply the URL, headers and translation."""

    name = "provider"

    def __init__(self, client: httpx2.AsyncClient, api_key: str | None) -> None:
        self.client = client
        self.api_key = api_key

    def auth_headers(self, api_key: str) -> dict[str, str]:
        raise NotImplementedError

    def error_from(self, response: httpx2.Response) -> GatewayError:
        raise NotImplementedError

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise GatewayError(
                503,
                "upstream_error",
                "provider_not_configured",
                f"The gateway has no API key for {self.name}.",
            )
        return self.auth_headers(self.api_key)

    async def post_json(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = self._headers()
        try:
            response = await self.client.post(url, json=payload, headers=headers)
        except httpx2.TransportError as exc:
            raise from_transport_error(self.name, exc) from exc
        if response.status_code != 200:
            raise self.error_from(response)
        return self.parse(response.text)

    async def post_sse(self, url: str, payload: dict[str, Any]) -> AsyncIterator[str]:
        headers = self._headers()
        try:
            async with self.client.stream("POST", url, json=payload, headers=headers) as response:
                if response.status_code != 200:
                    await response.aread()
                    raise self.error_from(response)
                async for data in sse_data(response):
                    yield data
        except httpx2.TransportError as exc:
            raise from_transport_error(self.name, exc) from exc

    def parse(self, text: str) -> dict[str, Any]:
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise upstream_error(f"{self.name} returned an unreadable response.")
        return data


def error_object(response: httpx2.Response) -> dict[str, Any]:
    """The `error` object of an error response, or {} (a proxy may answer in HTML)."""
    try:
        error = response.json()["error"]
    except (ValueError, KeyError, TypeError):
        return {}
    return error if isinstance(error, dict) else {}
