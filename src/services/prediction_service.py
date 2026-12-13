"""
Prediction Service Module
Customer Support Intelligence Platform

Production thread-safe ML inference service that:
- Loads TF-IDF vectorizer, Category model, Priority model, and optional metadata
  once into memory for low-latency (< 50 ms) inference (BRD NFR-1).
- Reuses clean_ticket_text() from src.ml.preprocessing to prevent train-serving skew.
- Strictly validates probability arrays (finite, within [0.0, 1.0], sum ≈ 1.0).
- Delegates final routing, confidence gates, and dual-SLA setup to routing_service.
"""

from datetime import datetime
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Optional, Tuple, Union

import joblib
import numpy as np

from src.ml.preprocessing import clean_ticket_text
from src.services.routing_service import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    TicketPriority,
    route_ticket,
)

_PROB_SUM_TOLERANCE = 1e-4


def _validate_threshold(value: float) -> float:
    """Validate that confidence_threshold is a finite float in [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid confidence_threshold: {value!r}. Expected float in [0.0, 1.0].")
    numeric = float(value)
    if math.isnan(numeric) or math.isinf(numeric) or not (0.0 <= numeric <= 1.0):
        raise ValueError(f"confidence_threshold must be between 0.0 and 1.0, got {value!r}.")
    return numeric


class PredictionService:
    """
    Thread-safe ML prediction service for Category (6 classes) and Priority (4 classes).
    """

    def __init__(
        self,
        vectorizer_path: Optional[Union[str, Path]] = None,
        category_model_path: Optional[Union[str, Path]] = None,
        priority_model_path: Optional[Union[str, Path]] = None,
        metadata_path: Optional[Union[str, Path]] = None,
        confidence_threshold: Optional[float] = None,
    ):
        base_dir = Path(__file__).resolve().parent.parent.parent
        saved_dir = base_dir / "saved_models"

        self.vectorizer_path = Path(vectorizer_path or (saved_dir / "tfidf_vectorizer.joblib"))
        self.category_model_path = Path(category_model_path or (saved_dir / "category_model.joblib"))
        self.priority_model_path = Path(priority_model_path or (saved_dir / "priority_model.joblib"))
        self.metadata_path = Path(metadata_path or (saved_dir / "model_metadata.json"))

        self._explicit_threshold = (
            _validate_threshold(confidence_threshold) if confidence_threshold is not None else None
        )
        self.confidence_threshold: float = (
            self._explicit_threshold
            if self._explicit_threshold is not None
            else DEFAULT_CONFIDENCE_THRESHOLD
        )

        self.vectorizer: Any = None
        self.category_model: Any = None
        self.priority_model: Any = None
        self.metadata: Optional[dict[str, Any]] = None
        self.category_classes: Optional[list[str]] = None
        self.priority_classes: Optional[list[str]] = None

        self._is_loaded: bool = False
        self._load_lock = threading.Lock()

    @staticmethod
    def _load_joblib_artifact(path: Path, artifact_name: str) -> Any:
        """Load a required joblib artifact or raise FileNotFoundError / RuntimeError."""
        if not path.exists():
            raise FileNotFoundError(f"{artifact_name} not found at: {path}")
        try:
            return joblib.load(path)
        except Exception as exc:
            raise RuntimeError(f"Failed to load {artifact_name} from {path}: {exc}") from exc

    @staticmethod
    def _validate_classifier(model: Any, model_name: str) -> list[str]:
        """Ensure loaded classifier exposes predict_proba() and non-empty classes_."""
        if not callable(getattr(model, "predict_proba", None)):
            raise RuntimeError(f"{model_name} must implement a callable predict_proba() method.")
        classes = getattr(model, "classes_", None)
        if classes is None or len(classes) == 0:
            raise RuntimeError(f"{model_name} is missing a non-empty classes_ attribute.")
        return [str(c) for c in classes]

    def load_models(self) -> None:
        """
        Thread-safely load vectorizer, Category model, Priority model, and optional
        metadata once into memory. Keeps state unchanged if any artifact fails to load.
        """
        if self._is_loaded:
            return

        with self._load_lock:
            if self._is_loaded:
                return

            vectorizer = self._load_joblib_artifact(self.vectorizer_path, "TF-IDF vectorizer")
            if not callable(getattr(vectorizer, "transform", None)):
                raise RuntimeError("Loaded TF-IDF vectorizer must implement a callable transform() method.")

            category_model = self._load_joblib_artifact(self.category_model_path, "Category model")
            cat_classes = self._validate_classifier(category_model, "Category model")

            priority_model = self._load_joblib_artifact(self.priority_model_path, "Priority model")
            prio_classes = self._validate_classifier(priority_model, "Priority model")

            metadata: Optional[dict[str, Any]] = None
            threshold = (
                self._explicit_threshold
                if self._explicit_threshold is not None
                else DEFAULT_CONFIDENCE_THRESHOLD
            )

            if self.metadata_path.exists():
                try:
                    with open(self.metadata_path, "r", encoding="utf-8") as f:
                        metadata = json.load(f)
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to parse optional metadata file {self.metadata_path}: {exc}"
                    ) from exc

                if (
                    self._explicit_threshold is None
                    and isinstance(metadata, dict)
                    and isinstance(metadata.get("confidence_threshold"), dict)
                    and "default" in metadata["confidence_threshold"]
                ):
                    threshold = _validate_threshold(metadata["confidence_threshold"]["default"])

            # Perform a lightweight read-only forward pass on local references so
            # TF-IDF tokenization and SciPy sparse paths initialize during startup.
            warmup_cleaned = clean_ticket_text("Warmup", "System startup warmup")
            try:
                warmup_vec = vectorizer.transform([warmup_cleaned])
                _ = category_model.predict_proba(warmup_vec)
                _ = priority_model.predict_proba(warmup_vec)
            except Exception as exc:
                raise RuntimeError(f"Model warm-up inference failed: {exc}") from exc

            # Commit all loaded state together so failed loads leave _is_loaded == False
            self.vectorizer = vectorizer
            self.category_model = category_model
            self.priority_model = priority_model
            self.metadata = metadata
            self.category_classes = cat_classes
            self.priority_classes = prio_classes
            self.confidence_threshold = threshold
            self._is_loaded = True

    @staticmethod
    def _extract_top_prediction(model: Any, X_vec: Any, model_name: str) -> Tuple[str, float]:
        """
        Run predict_proba() on X_vec, validate probability integrity (finite,
        within [0.0, 1.0], sum ≈ 1.0), and return (top_label, confidence_score).
        """
        try:
            raw_probas = model.predict_proba(X_vec)
            probs = np.asarray(raw_probas[0], dtype=float)
        except Exception as exc:
            raise RuntimeError(f"{model_name} prediction failed: {exc}") from exc

        expected_len = len(model.classes_)
        if probs.ndim != 1 or len(probs) != expected_len or expected_len == 0:
            raise RuntimeError(
                f"{model_name} returned invalid probability shape {probs.shape}; "
                f"expected ({expected_len},)."
            )

        if not np.all(np.isfinite(probs)):
            raise RuntimeError(f"{model_name} returned non-finite probabilities (NaN or inf).")

        if not np.all((probs >= 0.0) & (probs <= 1.0)):
            raise RuntimeError(f"{model_name} returned probabilities outside [0.0, 1.0].")

        prob_sum = float(np.sum(probs))
        if not math.isclose(prob_sum, 1.0, abs_tol=_PROB_SUM_TOLERANCE):
            raise RuntimeError(
                f"{model_name} probabilities sum to {prob_sum:.6f}, expected ~1.0 "
                f"(tolerance +/-{_PROB_SUM_TOLERANCE})."
            )

        top_idx = int(np.argmax(probs))
        label = str(model.classes_[top_idx])
        confidence = round(float(probs[top_idx]), 4)
        return label, confidence

    def predict(
        self,
        subject: Optional[str] = None,
        description: Optional[str] = None,
        text: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Preprocess customer text via clean_ticket_text(), run Category and Priority
        inference, and measure per-ticket inference latency (excluding model loading).
        """
        if not self._is_loaded:
            self.load_models()

        if text is not None:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Ticket text must be a non-empty string.")
            subj_input, desc_input = "", text
        else:
            has_subj = isinstance(subject, str) and bool(subject.strip())
            has_desc = isinstance(description, str) and bool(description.strip())
            if not (has_subj or has_desc):
                raise ValueError("At least one of subject or description must be non-empty.")
            subj_input = subject if isinstance(subject, str) else ""
            desc_input = description if isinstance(description, str) else ""

        start_time = time.perf_counter()

        cleaned = clean_ticket_text(subj_input, desc_input)
        if not cleaned:
            raise ValueError("Ticket text contains no valid content after preprocessing.")

        try:
            X_vec = self.vectorizer.transform([cleaned])
        except Exception as exc:
            raise RuntimeError(f"TF-IDF vectorization failed: {exc}") from exc

        pred_category, cat_confidence = self._extract_top_prediction(
            self.category_model, X_vec, "Category model"
        )
        pred_priority, prio_confidence = self._extract_top_prediction(
            self.priority_model, X_vec, "Priority model"
        )

        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 4)
        requires_review = (
            cat_confidence < self.confidence_threshold
            or prio_confidence < self.confidence_threshold
        )

        return {
            "predicted_category": pred_category,
            "category_confidence": cat_confidence,
            "predicted_priority": pred_priority,
            "priority_confidence": prio_confidence,
            "confidence_threshold": self.confidence_threshold,
            "requires_human_review": requires_review,
            "latency_ms": latency_ms,
        }

    def predict_and_route(
        self,
        subject: Optional[str] = None,
        description: Optional[str] = None,
        text: Optional[str] = None,
        priority_override: Optional[Union[str, TicketPriority]] = None,
        created_at: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """
        Predict Category and Priority from user text, then apply deterministic
        routing, confidence safeguards, override validation, and dual-SLA calculation.
        """
        pred = self.predict(subject=subject, description=description, text=text)

        routing = route_ticket(
            category=pred["predicted_category"],
            predicted_priority=pred["predicted_priority"],
            category_confidence=pred["category_confidence"],
            priority_confidence=pred["priority_confidence"],
            priority_override=priority_override,
            created_at=created_at,
            confidence_threshold=self.confidence_threshold,
        )

        return {
            "predicted_category": pred["predicted_category"],
            "category_confidence": pred["category_confidence"],
            "predicted_priority": pred["predicted_priority"],
            "priority_confidence": pred["priority_confidence"],
            "confidence_threshold": pred["confidence_threshold"],
            "requires_human_review": routing["requires_human_review"],
            "priority": routing["priority"],
            "department": routing["department"],
            "sla_response_deadline": routing["sla_response_deadline"],
            "sla_resolution_deadline": routing["sla_resolution_deadline"],
            "response_hours": routing["response_hours"],
            "resolution_hours": routing["resolution_hours"],
            "sla_status": routing["sla_status"],
            "response_sla_status": routing["response_sla_status"],
            "resolution_sla_status": routing["resolution_sla_status"],
            "latency_ms": pred["latency_ms"],
        }


_singleton_lock = threading.Lock()
_prediction_service_instance: Optional[PredictionService] = None


def get_prediction_service() -> PredictionService:
    """Return the thread-safe singleton PredictionService instance."""
    global _prediction_service_instance
    if _prediction_service_instance is None:
        with _singleton_lock:
            if _prediction_service_instance is None:
                _prediction_service_instance = PredictionService()
    return _prediction_service_instance
