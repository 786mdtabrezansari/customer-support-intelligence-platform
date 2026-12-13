"""Machine Learning Inference & Benchmark Endpoints."""

from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from src.api.auth import STAFF_ROLES, ActorContext, require_roles
from src.api.dependencies import get_model_eval_repo_dep, get_prediction_service_dep
from src.api.exceptions import RESPONSES_STAFF_READ
from src.database.repository import ModelEvaluationRepository
from src.database.session import get_db
from src.schemas.ml import (
    MLPredictRequest,
    MLPredictResponse,
    ModelBenchmarkResponse,
    ModelEvaluationItem,
)
from src.services.prediction_service import PredictionService

router = APIRouter(prefix="/ml", tags=["Machine Learning"])


@router.post("/predict", response_model=MLPredictResponse, responses=RESPONSES_STAFF_READ)
def predict_ticket_triage(
    payload: MLPredictRequest,
    _actor: ActorContext = Depends(require_roles(*STAFF_ROLES)),
    prediction_service: PredictionService = Depends(get_prediction_service_dep),
) -> dict[str, Any]:
    """
    Run read-only ML prediction, confidence-gate checks, department routing,
    and initial SLA projection without persisting a ticket.
    """
    return prediction_service.predict_and_route(
        subject=payload.subject,
        description=payload.description,
        text=payload.text,
    )


@router.get("/benchmarks", response_model=ModelBenchmarkResponse, responses=RESPONSES_STAFF_READ)
def get_ml_benchmarks(
    db: Session = Depends(get_db),
    _actor: ActorContext = Depends(require_roles(*STAFF_ROLES)),
    repo: ModelEvaluationRepository = Depends(get_model_eval_repo_dep),
) -> ModelBenchmarkResponse:
    """Return persisted Category and Priority evaluation benchmarks and best models."""
    category_rows = repo.list_all(db, task_name="category")
    priority_rows = repo.list_all(db, task_name="priority")
    best_rows = repo.get_best_models(db)

    return ModelBenchmarkResponse(
        category_models=[ModelEvaluationItem.model_validate(row) for row in category_rows],
        priority_models=[ModelEvaluationItem.model_validate(row) for row in priority_rows],
        best_models={
            task: ModelEvaluationItem.model_validate(row)
            for task, row in best_rows.items()
        },
    )
