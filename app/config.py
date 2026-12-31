"""Settings, read from environment variables (and .env when running locally)."""

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None = None
    gemini_api_key: str | None = None
    enable_mock: bool = False
    connect_timeout_s: float = 5.0
    # While streaming this is the longest gap between two chunks, not the whole answer.
    read_timeout_s: float = 60.0
    cheaper_inference_api_key: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls) -> "Settings":
        # This gateway has no caller auth yet. An inherited key alone shouldn't
        # make a paid route available to every local client.
        cheaper_inference_key = None
        if os.getenv("ENABLE_CHEAPER_INFERENCE", "").lower() in {"1", "true"}:
            cheaper_inference_key = os.getenv("CHEAPER_INFERENCE_API_KEY", "").strip() or None
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY") or None,
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            cheaper_inference_api_key=cheaper_inference_key,
            enable_mock=os.getenv("ENABLE_MOCK_PROVIDER", "").lower() in {"1", "true"},
        )
