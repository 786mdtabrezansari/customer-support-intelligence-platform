"""Health & Readiness Endpoint (GET /health)."""

from fastapi import APIRouter, Depends

from src.api.dependencies import get_app_settings, get_prediction_service_dep
from src.core.config import Settings
from src.database.session import check_db_connection
from src.schemas.ticket import HealthResponse
from src.services.prediction_service import PredictionService

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    app_settings: Settings = Depends(get_app_settings),
    prediction_service: PredictionService = Depends(get_prediction_service_dep),
) -> HealthResponse:
    """
    Report live PostgreSQL reachability and ML model warmup status without
    triggering model loading or migrations.
    """
    db_ok = bool(check_db_connection())
    models_ok = bool(prediction_service._is_loaded)
    overall_status = "ok" if (db_ok and models_ok) else "degraded"

    return HealthResponse(
        status=overall_status,
        app_name=app_settings.APP_NAME,
        api_version=app_settings.API_VERSION,
        environment=app_settings.APP_ENV,
        database_connected=db_ok,
        models_loaded=models_ok,
    )
