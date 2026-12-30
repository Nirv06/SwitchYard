"""One JSON log line per model call: who served it, tokens, latency, first token.

Prompts and answers are never logged. Sprint 3 will write the same record to Postgres.
"""

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

logger = logging.getLogger("switchyard.calls")


@dataclass
class CallRecord:
    request_id: str
    model: str
    stream: bool
    provider: str | None = None
    status: int = 200
    error_code: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float | None = None
    # Time until the first visible text (or tool call). None if there was none, and
    # for non-streaming calls, where the caller gets everything at once.
    ttft_ms: float | None = None
    _start: float = field(default_factory=time.perf_counter, repr=False)

    def _elapsed_ms(self) -> float:
        return round((time.perf_counter() - self._start) * 1000, 2)

    def saw_usage(self, usage: dict[str, Any] | None) -> None:
        if usage:
            self.prompt_tokens = usage.get("prompt_tokens")
            self.completion_tokens = usage.get("completion_tokens")

    def saw_chunk(self, chunk: dict[str, Any]) -> None:
        self.saw_usage(chunk.get("usage"))
        if self.ttft_ms is None and any(
            (choice.get("delta") or {}).get(key)
            for choice in chunk.get("choices") or []
            for key in ("content", "tool_calls")
        ):
            self.ttft_ms = self._elapsed_ms()

    def failed(self, status: int, code: str) -> None:
        self.status = status
        self.error_code = code

    def write(self) -> None:
        self.latency_ms = self._elapsed_ms()
        record = {k: v for k, v in asdict(self).items() if not k.startswith("_")}
        logger.info(json.dumps(record))
