"""POST /v1/chat/completions."""

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from app.call_log import CallRecord
from app.errors import GatewayError
from app.providers.base import Provider
from app.registry import resolve
from app.schemas import ChatRequest

router = APIRouter()


@router.post("/v1/chat/completions")
async def chat_completions(body: ChatRequest, http_request: Request) -> Response:
    record = CallRecord(uuid.uuid4().hex, body.model, body.stream)
    http_request.state.request_id = record.request_id
    try:
        provider, upstream_model = resolve(body.model, http_request.app.state.providers)
        record.provider = provider.name
        if body.stream:
            # From here on the stream writes the record itself, when it ends.
            return await _start_stream(provider, upstream_model, body, record)
        result = await provider.complete(body, upstream_model)
    except GatewayError as exc:
        record.failed(exc.status, exc.code)
        record.write()
        raise
    except Exception:
        record.failed(500, "internal_error")
        record.write()
        raise
    result["model"] = body.model
    record.saw_usage(result.get("usage"))
    record.write()
    return JSONResponse(result, headers={"x-request-id": record.request_id})


async def _start_stream(
    provider: Provider, upstream_model: str, body: ChatRequest, record: CallRecord
) -> Response:
    chunks = provider.stream(body, upstream_model)
    # Wait for the first chunk before answering. Until then we can still return a real
    # HTTP error status; once the 200 is sent, it is too late.
    try:
        first = await anext(chunks)
    except StopAsyncIteration:
        raise GatewayError(
            502, "upstream_error", "upstream_stream_failed", f"{provider.name} sent no data."
        ) from None
    return ChatStream(first, chunks, body, record)


class ChatStream(StreamingResponse):
    """Sends chunks as SSE, and always closes the upstream and writes the record.

    The cleanup is in __call__, because a client may disconnect before the body
    generator has even started, and then its own `finally` would never run.
    """

    def __init__(
        self,
        first: dict[str, Any],
        chunks: AsyncIterator[dict[str, Any]],
        body: ChatRequest,
        record: CallRecord,
    ) -> None:
        self.first = first
        self.chunks = chunks
        self.public_model = body.model
        self.include_usage = bool(body.stream_options and body.stream_options.include_usage)
        self.record = record
        self.finished = False
        super().__init__(
            self._events(),
            media_type="text/event-stream",
            headers={
                "cache-control": "no-cache",
                "x-accel-buffering": "no",  # tell nginx-style proxies not to hold chunks back
                "x-request-id": record.request_id,
            },
        )

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            if not self.finished:
                self.record.failed(499, "client_disconnected")
            self.record.write()
            await self.chunks.aclose()

    async def _events(self) -> AsyncIterator[str]:
        try:
            if event := self._to_event(self.first):
                yield event
            async for chunk in self.chunks:
                if event := self._to_event(chunk):
                    yield event
        except Exception as exc:
            # The 200 is already sent, so the error goes in the stream. Leaving out
            # [DONE] makes sure a cut-off answer can't be mistaken for a complete one.
            if not isinstance(exc, GatewayError):
                exc = GatewayError(500, "internal_error", "internal_error", "Internal error.")
            self.record.failed(exc.status, exc.code)
            self.finished = True
            yield _sse(exc.body())
            return
        self.finished = True
        yield "data: [DONE]\n\n"

    def _to_event(self, chunk: dict[str, Any]) -> str | None:
        self.record.saw_chunk(chunk)
        chunk["model"] = self.public_model
        if not self.include_usage:
            chunk.pop("usage", None)
            if not chunk.get("choices"):  # the usage-only chunk, which the caller didn't ask for
                return None
        return _sse(chunk)


def _sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"
