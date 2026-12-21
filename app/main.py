"""Switchyard: a shared, OpenAI-compatible LLM gateway.

Sprint 1 only ships the service skeleton: one health-check endpoint.
"""

from fastapi import FastAPI

app = FastAPI(title="Switchyard", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Report that the service is up. Load balancers and CI call this."""
    return {"status": "ok"}
