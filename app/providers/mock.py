"""A fake provider: no network, no key, no cost. Used by tests and local demos."""

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

from app.schemas import ChatRequest


class MockProvider:
    name = "mock"

    def __init__(
        self,
        words: tuple[str, ...] = ("Hello", " from", " the", " mock", " provider."),
        delay_s: float = 0.0,
        error: Exception | None = None,
        fail_after: int = 0,
    ) -> None:
        """With `error` set, raise it: at once, or in streams after `fail_after` words."""
        self.words = words
        self.delay_s = delay_s
        self.error = error
        self.fail_after = fail_after
        self.closed = False  # lets tests check that an abandoned stream was cleaned up

    def _usage(self, request: ChatRequest) -> dict[str, int]:
        prompt = sum(len(str(m.content).split()) for m in request.messages)
        completion = len(self.words)
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }

    async def complete(self, request: ChatRequest, model: str) -> dict[str, Any]:
        await asyncio.sleep(self.delay_s)
        if self.error:
            raise self.error
        message = {"role": "assistant", "content": "".join(self.words)}
        return {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": self._usage(request),
        }

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[dict[str, Any]]:
        base = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
        }

        def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
            choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
            return base | {"choices": [choice]}

        try:
            if self.error and self.fail_after == 0:
                raise self.error
            yield chunk({"role": "assistant", "content": ""})
            for i, word in enumerate(self.words):
                if self.error and i == self.fail_after:
                    raise self.error
                await asyncio.sleep(self.delay_s)
                yield chunk({"content": word})
            yield chunk({}, "stop")
            yield base | {"choices": [], "usage": self._usage(request)}
        finally:
            self.closed = True
