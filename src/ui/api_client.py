"""REST API client for the Streamlit UI layer (Phase 7 Step 7.1).

Strictly adheres to ADR 0006: UI modules communicate with the backend exclusively
over HTTP/REST via ``httpx`` and never import ``src.database``, ``src.services``,
``src.ml``, or ``src.core.config``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Optional
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

DEFAULT_API_BASE_URL: str = "http://127.0.0.1:8000"
DEFAULT_API_TIMEOUT: float = 10.0
API_V1_PREFIX: str = "/api/v1"
_PROJECT_ENV_PATH: Path = Path(__file__).resolve().parent.parent.parent / ".env"


def _read_env_fallback(key: str) -> Optional[str]:
    """Read an environment variable, falling back to project-root .env if unset."""
    direct = os.environ.get(key)
    if direct is not None and direct.strip():
        return direct.strip()
    if not _PROJECT_ENV_PATH.is_file():
        return None
    try:
        for raw_line in _PROJECT_ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            env_key, _, env_val = line.partition("=")
            if env_key.strip() == key:
                cleaned = env_val.strip().strip('"').strip("'")
                return cleaned if cleaned else None
    except OSError:
        return None
    return None


def normalize_api_base_url(url: str) -> str:
    """Validate an HTTP/HTTPS API base URL and strip any trailing slash."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("API_BASE_URL must be a non-empty HTTP or HTTPS URL.")
    cleaned = url.strip()
    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"API_BASE_URL must use http:// or https:// with a valid host, got {url!r}."
        )
    if parsed.query or parsed.fragment:
        raise ValueError(
            f"API_BASE_URL must not include query parameters or fragments, got {url!r}."
        )
    return urlunsplit((scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))


def resolve_default_api_base_url() -> str:
    """Resolve and validate default API_BASE_URL from environment or .env."""
    raw = _read_env_fallback("API_BASE_URL") or DEFAULT_API_BASE_URL
    return normalize_api_base_url(raw)


def resolve_default_api_timeout() -> float:
    """Resolve and validate default API_TIMEOUT within (0.0, 60.0]."""
    raw = _read_env_fallback("API_TIMEOUT")
    if raw is None:
        return DEFAULT_API_TIMEOUT
    try:
        numeric = float(raw)
    except ValueError as exc:
        raise ValueError(f"API_TIMEOUT must be numeric, got {raw!r}.") from exc
    if not (0.0 < numeric <= 60.0):
        raise ValueError(f"API_TIMEOUT must be > 0.0 and <= 60.0, got {raw!r}.")
    return numeric


class APIClientError(Exception):
    """Base exception for backend REST communication failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        detail: Optional[Any] = None,
        retry_after: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.detail = detail
        self.retry_after = retry_after


class APIUnauthorizedError(APIClientError):
    """HTTP 401 authentication failure."""


class APIForbiddenError(APIClientError):
    """HTTP 403 insufficient role permissions."""


class APINotFoundError(APIClientError):
    """HTTP 404 resource not found (including uniform customer status lookup 404)."""


class APIConflictError(APIClientError):
    """HTTP 409 invalid state transition or optimistic conflict."""


class APIValidationError(APIClientError):
    """HTTP 400 or 422 request validation failure."""


class APIRateLimitError(APIClientError):
    """HTTP 429 rate limit exceeded."""


class APIServerError(APIClientError):
    """HTTP 5xx backend error."""


class APIConnectionError(APIClientError):
    """Network timeout, DNS error, or unreachable FastAPI backend."""


_STATUS_EXCEPTION_MAP: dict[int, type[APIClientError]] = {
    400: APIValidationError,
    401: APIUnauthorizedError,
    403: APIForbiddenError,
    404: APINotFoundError,
    409: APIConflictError,
    422: APIValidationError,
    429: APIRateLimitError,
}


def _parse_retry_after(headers: Mapping[str, str]) -> Optional[float]:
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    try:
        value = float(raw.strip())
        return value if value >= 0.0 else None
    except ValueError:
        return None


def _extract_error_message(response: httpx.Response) -> tuple[str, Optional[Any]]:
    """Extract sanitized message and structured detail from a backend error response."""
    detail: Optional[Any] = None
    try:
        payload = response.json()
    except ValueError:
        text = response.text.strip()
        fallback = text or response.reason_phrase or f"HTTP {response.status_code}"
        return fallback, None

    if isinstance(payload, dict):
        detail = payload.get("detail", payload)
        if isinstance(detail, str) and detail.strip():
            return detail.strip(), detail
        if isinstance(detail, list):
            parts: list[str] = []
            for item in detail:
                if isinstance(item, dict):
                    loc = ".".join(str(p) for p in item.get("loc", []) if p != "body")
                    msg = str(item.get("msg", "Invalid value")).strip()
                    parts.append(f"{loc}: {msg}" if loc else msg)
                else:
                    parts.append(str(item))
            if parts:
                return "; ".join(parts), detail
        for key in ("message", "error"):
            candidate = payload.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip(), detail

    return response.reason_phrase or f"HTTP {response.status_code}", detail


def _encode_path_segment(value: str, label: str = "ticket_identifier") -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string.")
    return quote(value.strip(), safe="")


class SupportAPIClient:
    """Connection-pooled synchronous REST client for all 15 FastAPI endpoints."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
        *,
        transport: Optional[httpx.BaseTransport] = None,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.base_url: str = (
            normalize_api_base_url(base_url)
            if base_url is not None
            else resolve_default_api_base_url()
        )
        self.timeout: float = (
            float(timeout) if timeout is not None else resolve_default_api_timeout()
        )
        if not (0.0 < self.timeout <= 60.0):
            raise ValueError(f"timeout must be > 0.0 and <= 60.0, got {self.timeout!r}.")

        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout,
                headers={"Accept": "application/json"},
                transport=transport,
            )
            self._owns_client = True

    def close(self) -> None:
        """Close the underlying httpx.Client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "SupportAPIClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _build_headers(self, api_key: Optional[str]) -> Optional[dict[str, str]]:
        """Attach X-API-Key per request without mutating shared client headers."""
        if api_key is None:
            return None
        cleaned = api_key.strip()
        if not cleaned:
            return None
        return {"X-API-Key": cleaned}

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[dict[str, Any]] = None,
        json_body: Optional[dict[str, Any]] = None,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        headers = self._build_headers(api_key)
        try:
            response = self._client.request(
                method=method,
                url=path,
                params=params,
                json=json_body,
                headers=headers,
            )
        except httpx.TimeoutException as exc:
            raise APIConnectionError(
                f"Request to {self.base_url}{path} timed out after {self.timeout}s."
            ) from exc
        except httpx.RequestError as exc:
            raise APIConnectionError(
                f"Unable to reach backend API at {self.base_url}: {type(exc).__name__}."
            ) from exc

        if response.status_code >= 400:
            message, detail = _extract_error_message(response)
            retry_after = (
                _parse_retry_after(response.headers) if response.status_code == 429 else None
            )
            exc_cls = _STATUS_EXCEPTION_MAP.get(response.status_code)
            if exc_cls is None:
                exc_cls = APIServerError if response.status_code >= 500 else APIClientError
            raise exc_cls(
                message,
                status_code=response.status_code,
                detail=detail,
                retry_after=retry_after,
            )

        if not response.content:
            return {}
        try:
            data = response.json()
        except ValueError as exc:
            raise APIServerError(
                "Backend returned invalid JSON payload.",
                status_code=response.status_code,
            ) from exc
        if not isinstance(data, dict):
            raise APIServerError(
                "Expected JSON object response from backend API.",
                status_code=response.status_code,
            )
        return data

    # ------------------------------------------------------------------
    # 1. Health & Public Customer Endpoints
    # ------------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        """GET /health -> HealthResponse."""
        return self._request("GET", "/health")

    def create_ticket(
        self,
        *,
        customer_name: str,
        customer_email: str,
        subject: str,
        description: str,
        channel: str = "WEB",
        customer_phone: Optional[str] = None,
        priority_override: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """POST /api/v1/tickets -> TicketCreateResponse."""
        payload: dict[str, Any] = {
            "customer_name": customer_name,
            "customer_email": customer_email,
            "subject": subject,
            "description": description,
            "channel": channel,
        }
        if customer_phone is not None:
            payload["customer_phone"] = customer_phone
        if priority_override is not None:
            payload["priority_override"] = priority_override
        return self._request("POST", f"{API_V1_PREFIX}/tickets", json_body=payload, api_key=api_key)

    def lookup_customer_ticket_status(
        self,
        *,
        ticket_number: str,
        customer_email: str,
    ) -> dict[str, Any]:
        """POST /api/v1/tickets/status -> CustomerTicketStatusResponse."""
        return self._request(
            "POST",
            f"{API_V1_PREFIX}/tickets/status",
            json_body={
                "ticket_number": ticket_number,
                "customer_email": customer_email,
            },
        )

    # ------------------------------------------------------------------
    # 2. Staff Ticket Workbench & Lifecycle Endpoints
    # ------------------------------------------------------------------

    def list_tickets(
        self,
        *,
        status: Optional[str] = None,
        priority: Optional[str] = None,
        department: Optional[str] = None,
        sla_status: Optional[str] = None,
        requires_human_review: Optional[bool] = None,
        customer_id: Optional[int] = None,
        assigned_to: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """GET /api/v1/tickets -> TicketListResponse."""
        if customer_id is not None:
            if isinstance(customer_id, bool) or not isinstance(customer_id, int) or customer_id < 1:
                raise ValueError(f"customer_id must be an integer >= 1, got {customer_id!r}.")
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        optional_filters: dict[str, Any] = {
            "status": status,
            "priority": priority,
            "department": department,
            "sla_status": sla_status,
            "requires_human_review": requires_human_review,
            "customer_id": customer_id,
            "assigned_to": assigned_to,
            "search": search,
        }
        for key, value in optional_filters.items():
            if value is not None:
                params[key] = value
        return self._request("GET", f"{API_V1_PREFIX}/tickets", params=params, api_key=api_key)

    def get_ticket(
        self,
        ticket_identifier: str,
        *,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """GET /api/v1/tickets/{ticket_identifier} -> TicketResponse."""
        encoded = _encode_path_segment(ticket_identifier)
        return self._request("GET", f"{API_V1_PREFIX}/tickets/{encoded}", api_key=api_key)

    def assign_ticket(
        self,
        ticket_identifier: str,
        *,
        agent_name: str,
        notes: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """POST /api/v1/tickets/{ticket_identifier}/assign -> TicketActionResponse."""
        encoded = _encode_path_segment(ticket_identifier)
        payload: dict[str, Any] = {"agent_name": agent_name}
        if notes is not None:
            payload["notes"] = notes
        return self._request(
            "POST",
            f"{API_V1_PREFIX}/tickets/{encoded}/assign",
            json_body=payload,
            api_key=api_key,
        )

    def post_agent_reply(
        self,
        ticket_identifier: str,
        *,
        message_body: str,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """POST /api/v1/tickets/{ticket_identifier}/reply -> TicketActionResponse."""
        encoded = _encode_path_segment(ticket_identifier)
        return self._request(
            "POST",
            f"{API_V1_PREFIX}/tickets/{encoded}/reply",
            json_body={"message_body": message_body},
            api_key=api_key,
        )

    def override_priority(
        self,
        ticket_identifier: str,
        *,
        new_priority: str,
        reason: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """PATCH /api/v1/tickets/{ticket_identifier}/priority -> TicketActionResponse."""
        encoded = _encode_path_segment(ticket_identifier)
        payload: dict[str, Any] = {"new_priority": new_priority}
        if reason is not None:
            payload["reason"] = reason
        return self._request(
            "PATCH",
            f"{API_V1_PREFIX}/tickets/{encoded}/priority",
            json_body=payload,
            api_key=api_key,
        )

    def escalate_ticket(
        self,
        ticket_identifier: str,
        *,
        reason: str,
        new_priority: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """POST /api/v1/tickets/{ticket_identifier}/escalate -> TicketActionResponse."""
        encoded = _encode_path_segment(ticket_identifier)
        payload: dict[str, Any] = {"reason": reason}
        if new_priority is not None:
            payload["new_priority"] = new_priority
        return self._request(
            "POST",
            f"{API_V1_PREFIX}/tickets/{encoded}/escalate",
            json_body=payload,
            api_key=api_key,
        )

    def resolve_ticket(
        self,
        ticket_identifier: str,
        *,
        resolution_note: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """POST /api/v1/tickets/{ticket_identifier}/resolve -> TicketActionResponse."""
        encoded = _encode_path_segment(ticket_identifier)
        payload: dict[str, Any] = {}
        if resolution_note is not None:
            payload["resolution_note"] = resolution_note
        return self._request(
            "POST",
            f"{API_V1_PREFIX}/tickets/{encoded}/resolve",
            json_body=payload,
            api_key=api_key,
        )

    def close_ticket(
        self,
        ticket_identifier: str,
        *,
        notes: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """POST /api/v1/tickets/{ticket_identifier}/close -> TicketActionResponse."""
        encoded = _encode_path_segment(ticket_identifier)
        payload: dict[str, Any] = {}
        if notes is not None:
            payload["notes"] = notes
        return self._request(
            "POST",
            f"{API_V1_PREFIX}/tickets/{encoded}/close",
            json_body=payload,
            api_key=api_key,
        )

    # ------------------------------------------------------------------
    # 3. LLM, ML & Analytics Endpoints
    # ------------------------------------------------------------------

    def summarize_ticket(
        self,
        ticket_identifier: str,
        *,
        force_regenerate: bool = False,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """POST /api/v1/tickets/{ticket_identifier}/summarize -> TicketSummarizeResponse."""
        encoded = _encode_path_segment(ticket_identifier)
        return self._request(
            "POST",
            f"{API_V1_PREFIX}/tickets/{encoded}/summarize",
            json_body={"force_regenerate": force_regenerate},
            api_key=api_key,
        )

    def predict_triage(
        self,
        *,
        text: Optional[str] = None,
        subject: Optional[str] = None,
        description: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """POST /api/v1/ml/predict -> MLPredictResponse."""
        payload: dict[str, Any] = {}
        if text is not None:
            payload["text"] = text
        if subject is not None:
            payload["subject"] = subject
        if description is not None:
            payload["description"] = description
        return self._request(
            "POST",
            f"{API_V1_PREFIX}/ml/predict",
            json_body=payload,
            api_key=api_key,
        )

    def get_ml_benchmarks(self, *, api_key: Optional[str] = None) -> dict[str, Any]:
        """GET /api/v1/ml/benchmarks -> MLBenchmarksResponse."""
        return self._request("GET", f"{API_V1_PREFIX}/ml/benchmarks", api_key=api_key)

    def get_analytics_summary(self, *, api_key: Optional[str] = None) -> dict[str, Any]:
        """GET /api/v1/analytics/summary -> AnalyticsSummaryResponse."""
        return self._request("GET", f"{API_V1_PREFIX}/analytics/summary", api_key=api_key)
