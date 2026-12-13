"""
Multi-Model ML Training, Cross-Validation & Evaluation Module
Customer Support Intelligence Platform

Authoritative training pipeline aligned with docs/BRD.md and docs/SAD.md:
- Uses shared text cleaning from src.ml.preprocessing (no train-serving skew).
- Uses one reproducible 80/20 stratified split for fair algorithm comparison.
- Fits TF-IDF strictly on the 80% training split (zero test leakage).
- Selects winning models independently for Category (6 classes) and Priority
  (4 classes) via 5-fold Stratified CV Macro-F1 inside the training split.
- Evaluates all 4 BRD classifiers once on the untouched 20% test split and
  persists full benchmarks, confusion matrices, vectorizer, and winning models.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.ml.preprocessing import clean_ticket_text

DEFAULT_DATA_PATH = BASE_DIR / "data" / "processed" / "support_tickets_10k.csv"
DEFAULT_OUTPUT_DIR = BASE_DIR / "saved_models"
RANDOM_STATE = 42
PROVISIONAL_CONFIDENCE_THRESHOLD = 0.65


def load_and_prepare_dataset(data_path: Path = DEFAULT_DATA_PATH) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Load the raw CSV dataset, safely handle missing/empty text fields,
    and apply shared preprocessing from src.ml.preprocessing.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    df = pd.read_csv(data_path)
    required_cols = {"subject", "description", "category", "priority"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Missing required columns. Expected {required_cols}, got {set(df.columns)}")

    raw_rows = int(len(df))

    # Drop rows missing required target labels
    df = df.dropna(subset=["category", "priority"]).copy()

    # Safely convert missing subject/description to empty strings instead of "nan"
    df["subject"] = df["subject"].fillna("").astype(str)
    df["description"] = df["description"].fillna("").astype(str)
    df["category"] = df["category"].astype(str).str.strip().str.upper()
    df["priority"] = df["priority"].astype(str).str.strip().str.upper()

    df["cleaned_text"] = [
        clean_ticket_text(subj, desc)
        for subj, desc in zip(df["subject"], df["description"])
    ]

    # Filter out rows where both subject and description were empty after cleaning
    df = df[df["cleaned_text"].str.len() > 0].reset_index(drop=True)
    clean_rows = int(len(df))

    if clean_rows == 0:
        raise ValueError("No valid non-empty records remain after preprocessing.")

    stats = {
        "raw_rows": raw_rows,
        "clean_rows": clean_rows,
        "dropped_rows": raw_rows - clean_rows,
    }
    return df, stats


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create one reproducible stratified 80/20 split preserving joint (category, priority) balance.
    """
    stratify_key = df["category"] + "__" + df["priority"]
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_key,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def build_candidate_models(random_state: int = RANDOM_STATE) -> Dict[str, Any]:
    """Return fresh instances of the 4 BRD classification algorithms."""
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=random_state),
        "MultinomialNB": MultinomialNB(alpha=0.5),
        "CalibratedLinearSVC": CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, max_iter=2000, random_state=random_state, dual="auto"),
            method="sigmoid",
            cv=3,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=40,
            n_jobs=-1,
            random_state=random_state,
        ),
    }


def evaluate_models_for_task(
    task_name: str,
    X_train_vec: Any,
    X_test_vec: Any,
    y_train: pd.Series,
    y_test: pd.Series,
    random_state: int = RANDOM_STATE,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """
    Independently select and evaluate all 4 models for one classification target.

    1. Runs 5-fold Stratified CV strictly inside X_train_vec to select the best
       model by Macro-F1 without touching the held-out test split.
    2. Fits each algorithm on the full 80% training split and evaluates once on
       the completely unseen 20% test split.
    """
    labels = sorted(y_train.unique().tolist())
    cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    cv_candidates = build_candidate_models(random_state=random_state)
    final_candidates = build_candidate_models(random_state=random_state)

    cv_scores: Dict[str, float] = {}
    for name, cv_clf in cv_candidates.items():
        scores = cross_val_score(
            cv_clf,
            X_train_vec,
            y_train,
            cv=cv_splitter,
            scoring="f1_macro",
            n_jobs=-1,
        )
        cv_scores[name] = float(scores.mean())

    best_name = max(cv_scores, key=lambda k: cv_scores[k])

    results: Dict[str, Any] = {}
    fitted_models: Dict[str, Any] = {}

    print("\n" + "=" * 78)
    print(f"TASK: {task_name.upper()} ({len(labels)} classes) | Selection via 5-Fold Train CV Macro-F1")
    print("=" * 78)

    for name, clf in final_candidates.items():
        clf.fit(X_train_vec, y_train)
        fitted_models[name] = clf

        preds = clf.predict(X_test_vec)
        probas = clf.predict_proba(X_test_vec)

        acc = float(accuracy_score(y_test, preds))
        p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
            y_test, preds, average="macro", zero_division=0
        )
        p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
            y_test, preds, average="weighted", zero_division=0
        )
        t_log_loss = float(log_loss(y_test, probas, labels=list(clf.classes_)))
        cm = confusion_matrix(y_test, preds, labels=labels).tolist()

        results[name] = {
            "cv_f1_macro": round(cv_scores[name], 6),
            "accuracy": round(acc, 6),
            "precision_macro": round(float(p_mac), 6),
            "recall_macro": round(float(r_mac), 6),
            "f1_macro": round(float(f1_mac), 6),
            "precision_weighted": round(float(p_wt), 6),
            "recall_weighted": round(float(r_wt), 6),
            "f1_weighted": round(float(f1_wt), 6),
            "log_loss": round(t_log_loss, 6),
            "confusion_matrix_labels": labels,
            "confusion_matrix": cm,
            "is_selected": name == best_name,
        }

        tag = " [SELECTED]" if name == best_name else ""
        print(
            f"{name:20s} | CV_F1={cv_scores[name]:.4f} | Test Acc={acc:.4f} | "
            f"F1_mac={f1_mac:.4f} | F1_wt={f1_wt:.4f} | LogLoss={t_log_loss:.4f}{tag}"
        )

    return best_name, fitted_models, results


def train_and_save(
    data_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Dict[str, Any]:
    """Execute the full preprocessing, vectorization, training, evaluation, and saving flow."""
    df, prep_stats = load_and_prepare_dataset(data_path)
    train_df, test_df = split_dataset(df, test_size=0.2, random_state=RANDOM_STATE)

    # Fit TF-IDF strictly on training split so test vocabulary never leaks
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(train_df["cleaned_text"])
    X_test_vec = vectorizer.transform(test_df["cleaned_text"])

    cat_best_name, cat_fitted, cat_benchmarks = evaluate_models_for_task(
        "category",
        X_train_vec,
        X_test_vec,
        train_df["category"],
        test_df["category"],
        random_state=RANDOM_STATE,
    )

    prio_best_name, prio_fitted, prio_benchmarks = evaluate_models_for_task(
        "priority",
        X_train_vec,
        X_test_vec,
        train_df["priority"],
        test_df["priority"],
        random_state=RANDOM_STATE,
    )

    cat_model = cat_fitted[cat_best_name]
    prio_model = prio_fitted[prio_best_name]

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, output_dir / "tfidf_vectorizer.joblib")
    joblib.dump(cat_model, output_dir / "category_model.joblib")
    joblib.dump(prio_model, output_dir / "priority_model.joblib")

    metadata: Dict[str, Any] = {
        "dataset_path": str(data_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "preprocessing": {
            "module": "src.ml.preprocessing.clean_ticket_text",
            **prep_stats,
        },
        "split": {
            "strategy": "Stratified 80/20 on category__priority",
            "random_state": RANDOM_STATE,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "selection_cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        },
        "tfidf_configuration": {
            "max_features": 5000,
            "ngram_range": [1, 2],
            "sublinear_tf": True,
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
        },
        "confidence_threshold": {
            "default": PROVISIONAL_CONFIDENCE_THRESHOLD,
            "status": "provisional",
        },
        "category_classes": [str(c) for c in cat_model.classes_],
        "priority_classes": [str(c) for c in prio_model.classes_],
        "selected_category_model": cat_best_name,
        "selected_priority_model": prio_best_name,
        "benchmarks": {
            "category": cat_benchmarks,
            "priority": prio_benchmarks,
        },
        "training_date": datetime.now(timezone.utc).isoformat(),
    }

    with open(output_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved artifacts to {output_dir}:")
    print("  - tfidf_vectorizer.joblib")
    print(f"  - category_model.joblib ({cat_best_name})")
    print(f"  - priority_model.joblib ({prio_best_name})")
    print("  - model_metadata.json")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Category and Priority classifiers on 10k dataset.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to 10k CSV dataset.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for artifacts.")
    args = parser.parse_args()

    train_and_save(data_path=args.data, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
