"""
Model Benchmark Seeder Module
Customer Support Intelligence Platform

Idempotently seeds Category and Priority model evaluation metrics and labeled
confusion matrices from saved_models/model_metadata.json into ModelEvaluation.
"""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.core.config import settings
from src.database.models import ModelEvaluation
from src.database.session import SessionLocal

_ALLOWED_TASKS: tuple[str, ...] = ("category", "priority")


def _parse_training_date(raw_value: Optional[str]) -> datetime:
    """Parse ISO-8601 training_date string into timezone-aware UTC datetime."""
    if not raw_value:
        return datetime.now(timezone.utc)
    if not isinstance(raw_value, str):
        raise ValueError(f"Invalid training_date in metadata: {raw_value!r}.")
    parsed = datetime.fromisoformat(raw_value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _validate_metric(value: Any, field_name: str) -> float:
    """Validate an evaluation metric is finite and within [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid metric {field_name}: {value!r}.")
    numeric = float(value)
    if math.isnan(numeric) or math.isinf(numeric) or not (0.0 <= numeric <= 1.0):
        raise ValueError(f"Metric {field_name} must be in [0.0, 1.0], got {value!r}.")
    return numeric


def seed_model_evaluations(
    db: Session,
    metadata_path: Optional[Path] = None,
) -> dict[str, int]:
    """
    Idempotently upsert category and priority benchmark metrics from
    model_metadata.json into model_evaluations inside the active session.
    """
    target_path = (
        Path(metadata_path)
        if metadata_path is not None
        else settings.SAVED_MODELS_DIR / "model_metadata.json"
    )
    if not target_path.exists():
        raise FileNotFoundError(f"Model metadata file not found at: {target_path}")

    try:
        metadata = json.loads(target_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse model metadata JSON at {target_path}: {exc}") from exc

    if not isinstance(metadata, dict) or not isinstance(metadata.get("benchmarks"), dict):
        raise ValueError("Model metadata JSON must contain a 'benchmarks' dictionary.")

    benchmarks: dict[str, Any] = metadata["benchmarks"]
    trained_at = _parse_training_date(metadata.get("training_date"))

    inserted = 0
    updated = 0

    for task_name in _ALLOWED_TASKS:
        task_models = benchmarks.get(task_name)
        if not isinstance(task_models, dict) or not task_models:
            raise ValueError(f"Missing or empty '{task_name}' section inside benchmarks.")

        for model_name, metrics in task_models.items():
            if not isinstance(metrics, dict):
                raise ValueError(f"Expected dict metrics for {task_name}/{model_name}.")

            labels = metrics.get("confusion_matrix_labels")
            matrix = metrics.get("confusion_matrix")
            if not isinstance(labels, list) or not isinstance(matrix, list):
                raise ValueError(
                    f"Missing confusion_matrix or confusion_matrix_labels for {task_name}/{model_name}."
                )

            accuracy = _validate_metric(metrics.get("accuracy"), "accuracy")
            precision_macro = _validate_metric(metrics.get("precision_macro"), "precision_macro")
            recall_macro = _validate_metric(metrics.get("recall_macro"), "recall_macro")
            f1_macro = _validate_metric(metrics.get("f1_macro"), "f1_macro")
            confusion_payload = {"labels": list(labels), "matrix": matrix}
            is_best = bool(metrics.get("is_selected", False))

            existing = db.scalar(
                select(ModelEvaluation).where(
                    ModelEvaluation.task_name == task_name,
                    ModelEvaluation.model_name == model_name,
                )
            )
            if existing is None:
                db.add(
                    ModelEvaluation(
                        task_name=task_name,
                        model_name=model_name,
                        accuracy=accuracy,
                        precision_macro=precision_macro,
                        recall_macro=recall_macro,
                        f1_macro=f1_macro,
                        confusion_matrix=confusion_payload,
                        is_best_model=is_best,
                        trained_at=trained_at,
                    )
                )
                inserted += 1
            else:
                existing.accuracy = accuracy
                existing.precision_macro = precision_macro
                existing.recall_macro = recall_macro
                existing.f1_macro = f1_macro
                existing.confusion_matrix = confusion_payload
                existing.is_best_model = is_best
                existing.trained_at = trained_at
                updated += 1

    db.flush()
    return {"inserted": inserted, "updated": updated, "total": inserted + updated}


def main(metadata_path: Optional[Path] = None) -> dict[str, int]:
    """Run idempotent seeding using SessionLocal against the configured database."""
    with SessionLocal() as db:
        try:
            summary = seed_model_evaluations(db, metadata_path=metadata_path)
            db.commit()
            return summary
        except Exception:
            db.rollback()
            raise


if __name__ == "__main__":
    result = main()
    print(f"Seeded model_evaluations: {result}")
