"""
FastAPI Application Factory & Entrypoint
Customer Support Intelligence Platform

Assembles the FastAPI ASGI application with:
- Startup lifespan ML model warmup (PredictionService.load_models) + DB probe
- Configured CORS middleware
- Typed domain/auth exception handlers
- Root /health route and /api/v1 domain routers
"""

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.dependencies import get_app_settings
from src.api.exceptions import register_exception_handlers
from src.api.routes.analytics import router as analytics_router
from src.api.routes.health import router as health_router
from src.api.routes.llm import router as llm_router
from src.api.routes.ml import router as ml_router
from src.api.routes.tickets import router as tickets_router
from src.core.config import Settings, get_settings
from src.database.session import check_db_connection
from src.services.prediction_service import get_prediction_service

logger = logging.getLogger(__name__)

_OPENAPI_TAGS: list[dict[str, str]] = [
    {"name": "Health", "description": "Service, PostgreSQL 16, and ML model readiness probes."},
    {"name": "Tickets", "description": "Multi-channel ticket intake, customer status lookup, queue, and lifecycle operations."},
    {"name": "Machine Learning", "description": "Low-latency TF-IDF + classifier inference and persisted benchmark metrics."},
    {"name": "LLM Assistant", "description": "Single-call SLA-aware ticket summarization and draft reply generation."},
    {"name": "Analytics", "description": "Live SLA distributions and overall/category/department MTTR operational metrics."},
]


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Warm up ML artifacts once on startup and verify initial DB connectivity."""
    predictor = get_prediction_service()
    try:
        predictor.load_models()
    except Exception as exc:
        logger.warning("ML model warmup failed during startup (%s).", exc.__class__.__name__)

    if not check_db_connection():
        logger.warning("Database connection check failed during API startup.")

    yield


def create_app(app_settings: Optional[Settings] = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_settings = app_settings if app_settings is not None else get_settings()

    fastapi_app = FastAPI(
        title=active_settings.API_TITLE,
        version=active_settings.API_VERSION,
        description=(
            "FastAPI REST backend for automated ticket triage, O(1) dual-SLA tracking, "
            "SLA-aware single-call LLM drafting, sanitized customer status lookup, and "
            "operational MTTR analytics."
        ),
        openapi_tags=_OPENAPI_TAGS,
        lifespan=lifespan,
    )

    if app_settings is not None:
        fastapi_app.dependency_overrides[get_app_settings] = lambda: active_settings

    allow_origins = active_settings.CORS_ORIGINS
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=("*" not in allow_origins),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(fastapi_app)

    fastapi_app.include_router(health_router)
    api_prefix = active_settings.API_PREFIX
    fastapi_app.include_router(tickets_router, prefix=api_prefix)
    fastapi_app.include_router(ml_router, prefix=api_prefix)
    fastapi_app.include_router(llm_router, prefix=api_prefix)
    fastapi_app.include_router(analytics_router, prefix=api_prefix)

    return fastapi_app


app: FastAPI = create_app()
