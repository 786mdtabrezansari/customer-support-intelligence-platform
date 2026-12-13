"""
FastAPI Dependency Providers
Customer Support Intelligence Platform

Centralizes Settings, ML Predictor, TicketService, LLMService, and repository
providers cleanly for FastAPI Depends() injection and test overrides.
"""

from collections import deque
import math
import threading
import time
from typing import Callable

from fastapi import Depends, Request

from src.api.exceptions import RateLimitExceededError
from src.core.config import Settings, get_settings
from src.database.repository import ModelEvaluationRepository
from src.services.llm_service import LLMService
from src.services.prediction_service import PredictionService, get_prediction_service
from src.services.ticket_service import TicketService


def get_app_settings() -> Settings:
    """Provide validated application Settings singleton."""
    return get_settings()


def get_prediction_service_dep() -> PredictionService:
    """Provide the thread-safe singleton PredictionService."""
    return get_prediction_service()


def get_ticket_service_dep(
    app_settings: Settings = Depends(get_app_settings),
    prediction_service: PredictionService = Depends(get_prediction_service_dep),
) -> TicketService:
    """Provide TicketService wired with configured thresholds and predictor."""
    return TicketService(
        prediction_service=prediction_service,
        confidence_threshold=app_settings.CONFIDENCE_THRESHOLD,
        approaching_sla_ratio=app_settings.APPROACHING_SLA_RATIO,
    )


def get_llm_service_dep(
    app_settings: Settings = Depends(get_app_settings),
) -> LLMService:
    """Provide LLMService configured from active Settings."""
    return LLMService(
        api_key=app_settings.OPENAI_API_KEY,
        model=app_settings.OPENAI_MODEL,
        timeout=app_settings.API_TIMEOUT,
        approaching_sla_ratio=app_settings.APPROACHING_SLA_RATIO,
    )


def get_model_eval_repo_dep() -> ModelEvaluationRepository:
    """Provide read-only ModelEvaluationRepository instance."""
    return ModelEvaluationRepository()


class SlidingWindowRateLimiter:
    """
    Lightweight thread-safe in-memory sliding-window rate limiter.

    Limitations (Interim Phase 6.5 Protection):
    - Enforced per-process only; counts reset on server restart and are not shared
      across multiple uvicorn workers or container replicas.
    - Intended to throttle sequential CS-XXXXX guessing against known emails,
      not as a replacement for distributed WAF/Redis rate limiting or ADR 0005 JWT auth.
    """

    def __init__(
        self,
        *,
        max_requests: int = 10,
        window_seconds: float = 60.0,
        time_fn: Callable[[], float] = time.monotonic,
        max_tracked_keys: int = 5000,
    ):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._time_fn = time_fn
        self._max_tracked_keys = max_tracked_keys
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check_and_record(self, client_key: str) -> None:
        """Raise RateLimitExceededError (HTTP 429) if client_key exceeds window quota."""
        now = float(self._time_fn())
        cutoff = now - self.window_seconds

        with self._lock:
            dq = self._hits.get(client_key)
            if dq is None:
                if len(self._hits) >= self._max_tracked_keys:
                    # Prune expired buckets before adding a new client key.
                    stale = [
                        k
                        for k, q in self._hits.items()
                        if not q or q[-1] <= cutoff
                    ]
                    for k in stale:
                        del self._hits[k]
                dq = deque()
                self._hits[client_key] = dq

            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= self.max_requests:
                retry_after = max(1, int(math.ceil(dq[0] + self.window_seconds - now)))
                raise RateLimitExceededError(
                    detail="Too many ticket status lookup requests. Please wait and retry.",
                    retry_after_seconds=retry_after,
                )

            dq.append(now)


def get_customer_status_rate_limiter(request: Request) -> SlidingWindowRateLimiter:
    """Provide per-app-instance in-memory rate limiter for customer status lookups."""
    limiter = getattr(request.app.state, "customer_status_rate_limiter", None)
    if limiter is None:
        limiter = SlidingWindowRateLimiter(max_requests=10, window_seconds=60.0)
        request.app.state.customer_status_rate_limiter = limiter
    return limiter


def enforce_customer_status_rate_limit(
    request: Request,
    limiter: SlidingWindowRateLimiter = Depends(get_customer_status_rate_limiter),
) -> None:
    """Throttle bursts against POST /api/v1/tickets/status using client socket IP."""
    # Do not trust spoofable X-Forwarded-For headers without an explicit proxy trust boundary.
    client_key = request.client.host if request.client and request.client.host else "unknown"
    limiter.check_and_record(client_key)
