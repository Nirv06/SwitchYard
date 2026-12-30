"""One error type for the whole gateway, always rendered in OpenAI's error format."""

from typing import Any

import httpx2


class GatewayError(Exception):
    def __init__(
        self,
        status: int,
        type: str,
        code: str,
        message: str,
        *,
        param: str | None = None,
        retry_after: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.type = type
        self.code = code
        self.message = message
        self.param = param
        self.retry_after = retry_after

    def body(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.type,
                "param": self.param,
                "code": self.code,
            }
        }

    @property
    def headers(self) -> dict[str, str]:
        return {"retry-after": self.retry_after} if self.retry_after else {}


def bad_request(code: str, message: str, param: str | None = None) -> GatewayError:
    return GatewayError(400, "invalid_request_error", code, message, param=param)


def upstream_error(message: str, code: str = "upstream_error", status: int = 502) -> GatewayError:
    return GatewayError(status, "upstream_error", code, message)


def from_upstream_status(
    provider: str, status: int, message: str, retry_after: str | None = None
) -> GatewayError:
    """Translate a provider's HTTP error into the status our caller should see."""
    if status == 429:
        return GatewayError(
            429,
            "rate_limit_error",
            "upstream_rate_limited",
            f"{provider} rate limit reached. Try again later.",
            retry_after=retry_after,
        )
    if status in (401, 403):
        # The gateway's own provider key was rejected. A 401 here would wrongly
        # tell callers that *their* key is bad.
        return upstream_error(
            f"{provider} rejected the gateway's credentials.", "upstream_auth_failed"
        )
    if status == 404:
        return upstream_error(f"{provider} does not know this model.", "upstream_model_not_found")
    if status == 503:
        return upstream_error(f"{provider} is unavailable.", "upstream_unavailable", 503)
    if 400 <= status < 500:
        return bad_request("upstream_rejected_request", f"{provider}: {message}")
    return upstream_error(f"{provider} failed with HTTP {status}.")


def from_transport_error(provider: str, exc: httpx2.TransportError) -> GatewayError:
    if isinstance(exc, httpx2.TimeoutException):
        return upstream_error(f"{provider} timed out.", "upstream_timeout", 504)
    return upstream_error(f"Could not reach {provider}.", "upstream_unreachable")
