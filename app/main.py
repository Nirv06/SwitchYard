"""Switchyard: a shared, OpenAI-compatible LLM gateway."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app import chat
from app.config import Settings
from app.errors import GatewayError, bad_request
from app.providers.base import Provider
from app.providers.cheaper_inference import CheaperInferenceProvider
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.mock import MockProvider


def build_providers(settings: Settings, client: httpx2.AsyncClient) -> dict[str, Provider]:
    providers: dict[str, Provider] = {
        "groq": GroqProvider(client, settings.groq_api_key),
        "gemini": GeminiProvider(client, settings.gemini_api_key),
    }
    if settings.cheaper_inference_api_key:
        providers["cheaper-inference"] = CheaperInferenceProvider(
            client, settings.cheaper_inference_api_key
        )
    if settings.enable_mock:
        providers["mock"] = MockProvider(delay_s=0.1)
    return providers


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    load_dotenv()
    settings = Settings.from_env()
    timeout = httpx2.Timeout(settings.read_timeout_s, connect=settings.connect_timeout_s)
    # One shared client, so connections to the providers are reused between requests.
    async with httpx2.AsyncClient(timeout=timeout) as client:
        app.state.providers = build_providers(settings, client)
        yield


def _configure_call_log() -> None:
    logger = logging.getLogger("switchyard.calls")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())


_configure_call_log()
app = FastAPI(title="Switchyard", version="0.2.0", lifespan=lifespan)
app.include_router(chat.router)


def _error_response(request: Request, error: GatewayError) -> JSONResponse:
    headers = error.headers
    if request_id := getattr(request.state, "request_id", None):
        headers["x-request-id"] = request_id
    return JSONResponse(error.body(), status_code=error.status, headers=headers)


@app.exception_handler(GatewayError)
async def on_gateway_error(request: Request, exc: GatewayError) -> JSONResponse:
    return _error_response(request, exc)


@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    first = exc.errors()[0]
    param = ".".join(str(part) for part in first["loc"][1:]) or None
    message = f"{param}: {first['msg']}" if param else first["msg"]
    return _error_response(request, bad_request("invalid_request", message, param))


@app.exception_handler(HTTPException)
async def on_http_error(request: Request, exc: HTTPException) -> JSONResponse:
    error = GatewayError(exc.status_code, "invalid_request_error", "http_error", str(exc.detail))
    return _error_response(request, error)


@app.exception_handler(Exception)
async def on_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    # Starlette still logs the traceback; the caller only learns that we failed.
    error = GatewayError(500, "internal_error", "internal_error", "Internal gateway error.")
    return _error_response(request, error)


@app.get("/health")
def health() -> dict[str, str]:
    """Report that the service is up. Load balancers and CI call this."""
    return {"status": "ok"}
