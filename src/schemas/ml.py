"""
ML Prediction & Benchmark Schemas
Customer Support Intelligence Platform

Pydantic v2 contracts for standalone ML inference preview (prediction-only,
no manual override) and persisted Category/Priority model benchmarks.
"""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.ml.preprocessing import clean_ticket_text
from src.services.routing_service import Department, SLAStatus, TicketPriority


class MLPredictRequest(BaseModel):
    """
    Request payload for POST /api/v1/ml/predict (prediction-only, no priority_override).
    Supports either 'text' OR 'subject'/'description', rejects mixed/empty payloads,
    and validates meaningful content via clean_ticket_text(subject, description).
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    subject: Optional[str] = Field(default=None, max_length=255)
    description: Optional[str] = Field(default=None, max_length=10000)
    text: Optional[str] = Field(default=None, max_length=10255)

    @model_validator(mode="after")
    def validate_exclusive_and_meaningful_input(self) -> "MLPredictRequest":
        has_text = self.text is not None
        has_fields = self.subject is not None or self.description is not None

        if has_text and has_fields:
            raise ValueError("Provide either 'text' OR 'subject'/'description', not both.")

        if has_text:
            if not self.text:
                raise ValueError("'text' must be a non-empty string.")
            cleaned = clean_ticket_text("", self.text)
        else:
            subj = self.subject or ""
            desc = self.description or ""
            if not (subj or desc):
                raise ValueError(
                    "Provide either 'text' or at least one non-empty 'subject' or 'description'."
                )
            cleaned = clean_ticket_text(subj, desc)

        if not cleaned:
            raise ValueError(
                "Input text contains no valid content after preprocessing."
            )
        return self


class MLPredictResponse(BaseModel):
    """Response payload matching PredictionService.predict_and_route()."""

    predicted_category: str
    category_confidence: float = Field(..., ge=0.0, le=1.0)
    predicted_priority: TicketPriority
    priority_confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_threshold: float = Field(..., ge=0.0, le=1.0)
    requires_human_review: bool
    priority: TicketPriority
    department: Department
    sla_response_deadline: datetime
    sla_resolution_deadline: datetime
    response_hours: int
    resolution_hours: int
    sla_status: SLAStatus
    response_sla_status: SLAStatus
    resolution_sla_status: SLAStatus
    latency_ms: float = Field(..., ge=0.0)


class ConfusionMatrixData(BaseModel):
    """Labeled confusion matrix structure stored in ModelEvaluation.confusion_matrix."""

    model_config = ConfigDict(from_attributes=True)

    labels: list[str]
    matrix: list[list[int]]


class ModelEvaluationItem(BaseModel):
    """ORM-backed evaluation metrics for a single trained classifier."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    task_name: Literal["category", "priority"]
    model_name: str
    accuracy: float = Field(..., ge=0.0, le=1.0)
    precision_macro: float = Field(..., ge=0.0, le=1.0)
    recall_macro: float = Field(..., ge=0.0, le=1.0)
    f1_macro: float = Field(..., ge=0.0, le=1.0)
    confusion_matrix: ConfusionMatrixData
    is_best_model: bool
    trained_at: datetime


class ModelBenchmarkResponse(BaseModel):
    """Combined benchmark response for Category and Priority evaluation suites."""

    category_models: list[ModelEvaluationItem]
    priority_models: list[ModelEvaluationItem]
    best_models: dict[str, ModelEvaluationItem]
