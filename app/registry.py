"""Which public model name goes to which provider, under which upstream name."""

from app.errors import GatewayError
from app.providers.base import Provider

# public name -> (provider, the provider's own model name)
MODELS: dict[str, tuple[str, str]] = {
    "gpt-oss-120b": ("groq", "openai/gpt-oss-120b"),
    "gpt-oss-20b": ("groq", "openai/gpt-oss-20b"),
    "gemini-3.8-flash": ("gemini", "gemini-3.8-flash"),
    "gemini-3.5-flash-lite": ("gemini", "gemini-3.5-flash-lite"),
    "cheaper-inference/gpt-4.1-mini": ("cheaper-inference", "gpt-4.1-mini"),
    "mock": ("mock", "mock"),
}


def resolve(model: str, providers: dict[str, Provider]) -> tuple[Provider, str]:
    provider_name, upstream_model = MODELS.get(model, ("", ""))
    provider = providers.get(provider_name)
    if provider is None:
        available = ", ".join(name for name, (p, _) in MODELS.items() if p in providers)
        raise GatewayError(
            404,
            "invalid_request_error",
            "model_not_found",
            f"Unknown model '{model}'. Available: {available}.",
            param="model",
        )
    return provider, upstream_model
