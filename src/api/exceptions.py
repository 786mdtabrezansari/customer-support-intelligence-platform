"""
API Exception Types & FastAPI Handler Registration
Customer Support Intelligence Platform

Maps explicit domain and authorization exceptions to HTTP status codes while
preserving native FastAPI 422 validation responses and 500 internal errors
(never globally catching bare ValueError).
"""

import logging
from typing import Any, Optional

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from src.schemas.ticket import APIErrorResponse
from src.services.ticket_service import InvalidStateTransitionError, TicketNotFoundError

logger = logging.getLogger(__name__)

# Shared OpenAPI error response mappings so Swagger UI and /openapi.json accurately
# reflect all domain, auth, and rate-limit responses without altering runtime behavior.
_ERR_401: dict[int | str, dict[str, Any]] = {
    401: {"model": APIErrorResponse, "description": "Missing or invalid X-API-Key header."}
}
_ERR_403: dict[int | str, dict[str, Any]] = {
    403: {"model": APIErrorResponse, "description": "Insufficient role permissions."}
}
_ERR_404: dict[int | str, dict[str, Any]] = {
    404: {"model": APIErrorResponse, "description": "Ticket not found or verification mismatch."}
}
_ERR_409: dict[int | str, dict[str, Any]] = {
    409: {"model": APIErrorResponse, "description": "Invalid ticket lifecycle state or SLA conflict."}
}
_ERR_429: dict[int | str, dict[str, Any]] = {
    429: {"model": APIErrorResponse, "description": "Interim rate limit exceeded (Retry-After header included)."}
}

RESPONSES_CREATE_TICKET: dict[int | str, dict[str, Any]] = {**_ERR_401, **_ERR_403}
RESPONSES_CUSTOMER_STATUS: dict[int | str, dict[str, Any]] = {**_ERR_404, **_ERR_429}
RESPONSES_STAFF_READ: dict[int | str, dict[str, Any]] = {**_ERR_401, **_ERR_403}
RESPONSES_STAFF_TICKET_READ: dict[int | str, dict[str, Any]] = {**_ERR_401, **_ERR_403, **_ERR_404}
RESPONSES_STAFF_TICKET_MUTATION: dict[int | str, dict[str, Any]] = {
    **_ERR_401,
    **_ERR_403,
    **_ERR_404,
    **_ERR_409,
}
RESPONSES_SUPERVISOR_TICKET_MUTATION: dict[int | str, dict[str, Any]] = {
    **_ERR_401,
    **_ERR_403,
    **_ERR_404,
    **_ERR_409,
}


class AuthenticationError(Exception):
    """Raised when required authentication credentials are missing or invalid (HTTP 401)."""

    def __init__(
        self,
        detail: str = "Authentication credentials were not provided or are invalid.",
        headers: Optional[dict[str, str]] = None,
    ):
        super().__init__(detail)
        self.detail = detail
        self.headers = headers if headers is not None else {"WWW-Authenticate": "ApiKey"}


class AuthorizationError(Exception):
    """Raised when an authenticated actor lacks required role permissions (HTTP 403)."""

    def __init__(self, detail: str = "Insufficient permissions for this operation."):
        super().__init__(detail)
        self.detail = detail


class InvalidPredictionInputError(ValueError):
    """Typed fallback error for rejected prediction inputs outside schema parsing (HTTP 422)."""


class RateLimitExceededError(Exception):
    """Raised when an interim in-memory rate limit is exceeded (HTTP 429)."""

    def __init__(
        self,
        detail: str = "Too many requests. Please try again later.",
        retry_after_seconds: int = 60,
    ):
        super().__init__(detail)
        self.detail = detail
        self.retry_after_seconds = max(1, int(retry_after_seconds))


def register_exception_handlers(app: FastAPI) -> None:
    """Attach explicit domain, auth, and state-transition handlers onto the FastAPI app."""

    @app.exception_handler(AuthenticationError)
    def handle_authentication_error(
        request: Request, exc: AuthenticationError
    ) -> JSONResponse:
        logger.warning(
            "Authentication failed on %s %s (%s).",
            request.method,
            request.url.path,
            exc.__class__.__name__,
        )
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={"detail": exc.detail},
            headers=exc.headers,
        )

    @app.exception_handler(AuthorizationError)
    def handle_authorization_error(
        request: Request, exc: AuthorizationError
    ) -> JSONResponse:
        logger.warning(
            "Authorization denied on %s %s (%s).",
            request.method,
            request.url.path,
            exc.__class__.__name__,
        )
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={"detail": exc.detail},
        )

    @app.exception_handler(TicketNotFoundError)
    def handle_ticket_not_found(
        _request: Request, exc: TicketNotFoundError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc)},
        )

    @app.exception_handler(InvalidStateTransitionError)
    def handle_invalid_state_transition(
        _request: Request, exc: InvalidStateTransitionError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": str(exc)},
        )

    @app.exception_handler(InvalidPredictionInputError)
    def handle_invalid_prediction_input(
        _request: Request, exc: InvalidPredictionInputError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": str(exc)},
        )

    @app.exception_handler(RateLimitExceededError)
    def handle_rate_limit_exceeded(
        request: Request, exc: RateLimitExceededError
    ) -> JSONResponse:
        logger.warning(
            "Rate limit exceeded on %s %s (retry_after=%ss).",
            request.method,
            request.url.path,
            exc.retry_after_seconds,
        )
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": exc.detail},
            headers={"Retry-After": str(exc.retry_after_seconds)},
        )
