"""Settings, read from environment variables (and .env when running locally)."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None = None
    gemini_api_key: str | None = None
    enable_mock: bool = False
    connect_timeout_s: float = 5.0
    # While streaming this is the longest gap between two chunks, not the whole answer.
    read_timeout_s: float = 60.0

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY") or None,
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            enable_mock=os.getenv("ENABLE_MOCK_PROVIDER", "").lower() in {"1", "true"},
        )
