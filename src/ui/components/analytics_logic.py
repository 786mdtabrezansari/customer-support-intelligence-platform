"""Pure Python ML benchmark & operational analytics chart helpers (Phase 7 Step 7.5.1).

Strictly decoupled from Streamlit, ``src.ui.state``, ``src.database``,
``src.services``, ``src.ml``, ``src.core.config``, and ``src.schemas`` (ADR 0006).
Sentiment analysis and sentiment-derived fields are explicitly excluded.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

import pandas as pd
import plotly.graph_objects as go

from src.ui.components.sla_badges import parse_iso_datetime

ALLOWED_BENCHMARK_TASKS: tuple[str, ...] = ("category", "priority")

BENCHMARK_METRIC_KEYS: tuple[str, ...] = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
)

BENCHMARK_METRIC_LABELS: dict[str, str] = {
    "accuracy": "Accuracy",
    "precision_macro": "Precision (Macro)",
    "recall_macro": "Recall (Macro)",
    "f1_macro": "F1-Score (Macro)",
}

BENCHMARK_METRIC_COLORS: dict[str, str] = {
    "accuracy": "#1D4ED8",
    "precision_macro": "#0F766E",
    "recall_macro": "#D97706",
    "f1_macro": "#7C3AED",
}

PRIORITY_ORDER: tuple[str, ...] = ("CRITICAL", "HIGH", "MEDIUM", "LOW")

PRIORITY_COLOR_MAP: dict[str, str] = {
    "CRITICAL": "#991B1B",
    "HIGH": "#EA580C",
    "MEDIUM": "#CA8A04",
    "LOW": "#16A34A",
    "UNKNOWN": "#6B7280",
}

STATUS_ORDER: tuple[str, ...] = (
    "OPEN",
    "ASSIGNED",
    "IN_PROGRESS",
    "ESCALATED",
    "RESOLVED",
    "CLOSED",
)

STATUS_COLOR_MAP: dict[str, str] = {
    "OPEN": "#2563EB",
    "ASSIGNED": "#0891B2",
    "IN_PROGRESS": "#7C3AED",
    "ESCALATED": "#DC2626",
    "RESOLVED": "#16A34A",
    "CLOSED": "#4B5563",
    "UNKNOWN": "#6B7280",
}

SLA_STATUS_ORDER: tuple[str, ...] = (
    "ON_TRACK",
    "APPROACHING_DEADLINE",
    "BREACHED",
)

SLA_STATUS_LABELS: dict[str, str] = {
    "ON_TRACK": "On Track",
    "APPROACHING_DEADLINE": "Approaching Deadline",
    "BREACHED": "Breached",
}

SLA_STATUS_COLOR_MAP: dict[str, str] = {
    "ON_TRACK": "#16A34A",
    "APPROACHING_DEADLINE": "#EAB308",
    "BREACHED": "#DC2626",
}


def _safe_finite_float(
    value: Any,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> Optional[float]:
    """Convert value to a finite float within optional bounds, or return None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    if min_value is not None and numeric < min_value:
        return None
    if max_value is not None and numeric > max_value:
        return None
    return numeric


def _safe_non_negative_int(value: Any) -> Optional[int]:
    """Convert a finite numeric count >= 0 to int, returning None when invalid."""
    numeric = _safe_finite_float(value, min_value=0.0)
    if numeric is None:
        return None
    return int(round(numeric)) if math.isclose(numeric, round(numeric), abs_tol=1e-9) else int(numeric)


def _normalize_group_key(raw_key: Any) -> str:
    """Normalize category/priority/department/status keys consistently."""
    if not isinstance(raw_key, str):
        return "UNKNOWN"
    cleaned = raw_key.strip().upper()
    return cleaned if cleaned else "UNKNOWN"


def _format_trained_at(raw_value: Any) -> str:
    """Format an ISO timestamp or datetime into a readable UTC display label."""
    if raw_value is None:
        return "N/A"
    try:
        parsed = parse_iso_datetime(raw_value)
    except (TypeError, ValueError):
        return "N/A"
    if parsed is None:
        return "N/A"
    return parsed.strftime("%Y-%m-%d %H:%M UTC")


def _validate_benchmark_task(task_name: str) -> str:
    """Validate and normalize benchmark task name to 'category' or 'priority'."""
    if not isinstance(task_name, str):
        raise ValueError(
            f"Unsupported benchmark task {task_name!r}; expected one of {ALLOWED_BENCHMARK_TASKS}."
        )
    normalized = task_name.strip().lower()
    if normalized not in ALLOWED_BENCHMARK_TASKS:
        raise ValueError(
            f"Unsupported benchmark task {task_name!r}; expected one of {ALLOWED_BENCHMARK_TASKS}."
        )
    return normalized


def _build_empty_figure(title: str, message: str, *, height: int = 360) -> go.Figure:
    """Build a clean, non-crashing Plotly figure with a centered empty/error annotation."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 14, "color": "#4B5563"},
    )
    fig.update_layout(
        title=title,
        height=height,
        xaxis={"visible": False},
        yaxis={"visible": False},
        margin={"l": 30, "r": 30, "t": 55, "b": 30},
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def normalize_confusion_matrix(confusion_data: Any) -> dict[str, Any]:
    """Validate and normalize a confusion matrix payload into counts and row shares."""
    if not isinstance(confusion_data, Mapping):
        return {
            "valid": False,
            "labels": [],
            "matrix": [],
            "row_percentages": [],
            "total_samples": 0,
            "error": "No confusion matrix data available.",
        }

    raw_labels = confusion_data.get("labels")
    raw_matrix = confusion_data.get("matrix")
    if not isinstance(raw_labels, Sequence) or isinstance(raw_labels, (str, bytes)):
        return {
            "valid": False,
            "labels": [],
            "matrix": [],
            "row_percentages": [],
            "total_samples": 0,
            "error": "Confusion matrix labels are missing or invalid.",
        }
    if not isinstance(raw_matrix, Sequence) or isinstance(raw_matrix, (str, bytes)):
        return {
            "valid": False,
            "labels": [],
            "matrix": [],
            "row_percentages": [],
            "total_samples": 0,
            "error": "Confusion matrix values are missing or invalid.",
        }

    labels: list[str] = []
    for item in raw_labels:
        if not isinstance(item, str) or not item.strip():
            return {
                "valid": False,
                "labels": [],
                "matrix": [],
                "row_percentages": [],
                "total_samples": 0,
                "error": "Confusion matrix contains blank or invalid class labels.",
            }
        labels.append(item.strip().upper())

    size = len(labels)
    if size == 0 or len(raw_matrix) == 0:
        return {
            "valid": False,
            "labels": [],
            "matrix": [],
            "row_percentages": [],
            "total_samples": 0,
            "error": "Confusion matrix is empty.",
        }

    if len(raw_matrix) != size:
        return {
            "valid": False,
            "labels": [],
            "matrix": [],
            "row_percentages": [],
            "total_samples": 0,
            "error": (
                f"Confusion matrix row count ({len(raw_matrix)}) does not match "
                f"label count ({size})."
            ),
        }

    cleaned_matrix: list[list[int]] = []
    row_percentages: list[list[float]] = []
    total_samples = 0

    for row in raw_matrix:
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != size:
            return {
                "valid": False,
                "labels": [],
                "matrix": [],
                "row_percentages": [],
                "total_samples": 0,
                "error": "Confusion matrix dimensions are mismatched (expected square N x N matrix).",
            }
        cleaned_row: list[int] = []
        for cell in row:
            parsed_cell = _safe_non_negative_int(cell)
            if parsed_cell is None:
                return {
                    "valid": False,
                    "labels": [],
                    "matrix": [],
                    "row_percentages": [],
                    "total_samples": 0,
                    "error": "Confusion matrix contains invalid or non-finite cell counts.",
                }
            cleaned_row.append(parsed_cell)

        row_sum = sum(cleaned_row)
        total_samples += row_sum
        pct_row = [
            round((val / row_sum) * 100.0, 1) if row_sum > 0 else 0.0
            for val in cleaned_row
        ]
        cleaned_matrix.append(cleaned_row)
        row_percentages.append(pct_row)

    return {
        "valid": True,
        "labels": labels,
        "matrix": cleaned_matrix,
        "row_percentages": row_percentages,
        "total_samples": total_samples,
        "error": None,
    }


def normalize_benchmark_rows(
    payload: Optional[Mapping[str, Any]],
    task_name: str,
) -> list[dict[str, Any]]:
    """Normalize persisted ModelEvaluationItem entries for 'category' or 'priority'."""
    normalized_task = _validate_benchmark_task(task_name)
    if not isinstance(payload, Mapping):
        return []

    raw_rows = payload.get(f"{normalized_task}_models")
    if not isinstance(raw_rows, Sequence) or isinstance(raw_rows, (str, bytes)):
        return []

    best_map = payload.get("best_models")
    best_model_name: Optional[str] = None
    if isinstance(best_map, Mapping):
        best_entry = best_map.get(normalized_task)
        if isinstance(best_entry, Mapping) and isinstance(best_entry.get("model_name"), str):
            best_model_name = best_entry["model_name"].strip() or None

    normalized_rows: list[dict[str, Any]] = []
    for item in raw_rows:
        if not isinstance(item, Mapping):
            continue
        raw_name = item.get("model_name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        model_name = raw_name.strip()

        accuracy = _safe_finite_float(item.get("accuracy"), min_value=0.0, max_value=1.0)
        precision_macro = _safe_finite_float(
            item.get("precision_macro"), min_value=0.0, max_value=1.0
        )
        recall_macro = _safe_finite_float(item.get("recall_macro"), min_value=0.0, max_value=1.0)
        f1_macro = _safe_finite_float(item.get("f1_macro"), min_value=0.0, max_value=1.0)

        is_best_raw = item.get("is_best_model")
        is_best = bool(is_best_raw) if isinstance(is_best_raw, bool) else False
        if not is_best and best_model_name is not None and model_name == best_model_name:
            is_best = True

        trained_at_raw = item.get("trained_at")
        confusion = normalize_confusion_matrix(item.get("confusion_matrix"))

        normalized_rows.append(
            {
                "id": item.get("id"),
                "task_name": normalized_task,
                "model_name": model_name,
                "accuracy": round(accuracy, 4) if accuracy is not None else None,
                "precision_macro": (
                    round(precision_macro, 4) if precision_macro is not None else None
                ),
                "recall_macro": round(recall_macro, 4) if recall_macro is not None else None,
                "f1_macro": round(f1_macro, 4) if f1_macro is not None else None,
                "is_best_model": is_best,
                "trained_at": trained_at_raw,
                "trained_at_display": _format_trained_at(trained_at_raw),
                "confusion_matrix": confusion,
            }
        )

    normalized_rows.sort(
        key=lambda row: (
            0 if row["is_best_model"] else 1,
            -(row["f1_macro"] if row["f1_macro"] is not None else -1.0),
            -(row["accuracy"] if row["accuracy"] is not None else -1.0),
            row["model_name"].lower(),
        )
    )
    return normalized_rows


def get_best_benchmark_model(
    payload: Optional[Mapping[str, Any]],
    task_name: str,
) -> Optional[dict[str, Any]]:
    """Return the selected best model evaluation entry for a given task, if available."""
    rows = normalize_benchmark_rows(payload, task_name)
    for row in rows:
        if row["is_best_model"]:
            return row

    if isinstance(payload, Mapping):
        best_map = payload.get("best_models")
        normalized_task = _validate_benchmark_task(task_name)
        if isinstance(best_map, Mapping):
            best_entry = best_map.get(normalized_task)
            if isinstance(best_entry, Mapping):
                fallback_rows = normalize_benchmark_rows(
                    {f"{normalized_task}_models": [best_entry]},
                    normalized_task,
                )
                if fallback_rows:
                    fallback_rows[0]["is_best_model"] = True
                    return fallback_rows[0]

    return rows[0] if rows else None


def build_benchmark_comparison_df(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Convert normalized benchmark rows into a clean comparison DataFrame."""
    columns = [
        "Model",
        "Best Model",
        "Accuracy",
        "Precision (Macro)",
        "Recall (Macro)",
        "F1-Score (Macro)",
        "Trained At",
    ]
    records: list[dict[str, Any]] = []
    for row in rows:
        records.append(
            {
                "Model": row.get("model_name", "Unknown"),
                "Best Model": "Selected Best" if row.get("is_best_model") else "Candidate",
                "Accuracy": _safe_finite_float(row.get("accuracy"), min_value=0.0, max_value=1.0),
                "Precision (Macro)": _safe_finite_float(
                    row.get("precision_macro"), min_value=0.0, max_value=1.0
                ),
                "Recall (Macro)": _safe_finite_float(
                    row.get("recall_macro"), min_value=0.0, max_value=1.0
                ),
                "F1-Score (Macro)": _safe_finite_float(
                    row.get("f1_macro"), min_value=0.0, max_value=1.0
                ),
                "Trained At": str(row.get("trained_at_display") or _format_trained_at(row.get("trained_at"))),
            }
        )
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(records, columns=columns)


def build_benchmark_metric_figure(
    rows: Sequence[Mapping[str, Any]],
    *,
    task_name: str,
) -> go.Figure:
    """Build a grouped Plotly bar chart comparing Accuracy, Precision, Recall, and F1."""
    normalized_task = _validate_benchmark_task(task_name)
    title = f"{normalized_task.title()} Classifier Benchmark Comparison"

    valid_rows = [
        row
        for row in rows
        if isinstance(row, Mapping)
        and isinstance(row.get("model_name"), str)
        and row["model_name"].strip()
        and any(
            _safe_finite_float(row.get(metric_key), min_value=0.0, max_value=1.0) is not None
            for metric_key in BENCHMARK_METRIC_KEYS
        )
    ]
    if not valid_rows:
        return _build_empty_figure(title, "No valid benchmark evaluation metrics available.")

    x_labels = [
        f"{row['model_name']} ★" if row.get("is_best_model") else str(row["model_name"])
        for row in valid_rows
    ]

    fig = go.Figure()
    for metric_key in BENCHMARK_METRIC_KEYS:
        metric_label = BENCHMARK_METRIC_LABELS[metric_key]
        y_values: list[Optional[float]] = []
        text_labels: list[str] = []
        for row in valid_rows:
            val = _safe_finite_float(row.get(metric_key), min_value=0.0, max_value=1.0)
            y_values.append(val)
            text_labels.append(f"{val:.1%}" if val is not None else "N/A")

        fig.add_trace(
            go.Bar(
                name=metric_label,
                x=x_labels,
                y=y_values,
                text=text_labels,
                textposition="outside",
                marker_color=BENCHMARK_METRIC_COLORS[metric_key],
                hovertemplate=(
                    f"Model: %{{x}}<br>{metric_label}: %{{y:.4f}}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=title,
        barmode="group",
        height=400,
        xaxis_title="Classifier Model",
        yaxis_title="Score (0.0 – 1.0)",
        yaxis={"range": [0.0, 1.12], "tickformat": ".0%"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        margin={"l": 45, "r": 25, "t": 75, "b": 45},
    )
    return fig


def build_confusion_matrix_figure(
    confusion_data: Any,
    *,
    model_name: str,
    task_name: str,
) -> go.Figure:
    """Build a labeled Plotly confusion matrix heatmap for Category or Priority."""
    normalized_task = _validate_benchmark_task(task_name)
    safe_model = model_name.strip() if isinstance(model_name, str) and model_name.strip() else "Model"
    title = f"{normalized_task.title()} Confusion Matrix — {safe_model}"

    normalized = (
        dict(confusion_data)
        if isinstance(confusion_data, Mapping)
        and "valid" in confusion_data
        and "row_percentages" in confusion_data
        else normalize_confusion_matrix(confusion_data)
    )
    if not normalized.get("valid"):
        return _build_empty_figure(
            title,
            str(normalized.get("error") or "No confusion matrix available."),
            height=420,
        )

    labels: list[str] = normalized["labels"]
    matrix: list[list[int]] = normalized["matrix"]
    row_pcts: list[list[float]] = normalized["row_percentages"]

    cell_text = [
        [f"{count}<br>({pct:.1f}%)" for count, pct in zip(count_row, pct_row)]
        for count_row, pct_row in zip(matrix, row_pcts)
    ]

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=matrix,
                x=labels,
                y=labels,
                text=cell_text,
                texttemplate="%{text}",
                customdata=row_pcts,
                colorscale="Blues",
                colorbar={"title": "Count"},
                hovertemplate=(
                    "Actual: %{y}<br>"
                    "Predicted: %{x}<br>"
                    "Count: %{z}<br>"
                    "Row Recall Share: %{customdata:.1f}%<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title=title,
        height=440,
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        yaxis={"autorange": "reversed"},
        margin={"l": 65, "r": 30, "t": 60, "b": 55},
    )
    return fig


def prepare_distribution_series(
    raw_counts: Optional[Mapping[str, Any]],
    *,
    ordered_keys: Optional[Sequence[str]] = None,
    include_zero_ordered: bool = False,
    sort_by_count_desc: bool = True,
) -> list[dict[str, Any]]:
    """Normalize grouped ticket count mappings with deterministic ordering and shares."""
    normalized_counts: dict[str, int] = {}
    if isinstance(raw_counts, Mapping):
        for raw_key, raw_val in raw_counts.items():
            parsed = _safe_non_negative_int(raw_val)
            if parsed is None:
                continue
            key = _normalize_group_key(raw_key)
            normalized_counts[key] = normalized_counts.get(key, 0) + parsed

    series_items: list[dict[str, Any]] = []
    if ordered_keys is not None:
        canonical_keys = [_normalize_group_key(k) for k in ordered_keys]
        seen: set[str] = set()
        for key in canonical_keys:
            if key in seen:
                continue
            seen.add(key)
            count = normalized_counts.get(key, 0)
            if count > 0 or include_zero_ordered:
                series_items.append({"label": key, "count": count})
        for extra_key in sorted(k for k in normalized_counts if k not in seen):
            if normalized_counts[extra_key] > 0:
                series_items.append({"label": extra_key, "count": normalized_counts[extra_key]})
    else:
        entries = [
            {"label": key, "count": count}
            for key, count in normalized_counts.items()
            if count > 0
        ]
        if sort_by_count_desc:
            entries.sort(key=lambda item: (-item["count"], item["label"]))
        else:
            entries.sort(key=lambda item: item["label"])
        series_items.extend(entries)

    total = sum(item["count"] for item in series_items)
    for item in series_items:
        item["percentage"] = round((item["count"] / total) * 100.0, 1) if total > 0 else 0.0
    return series_items


def prepare_sla_health_series(
    live_sla_counts: Optional[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize live SLA counts into canonical ON_TRACK / APPROACHING_DEADLINE / BREACHED order."""
    mapped_counts: dict[str, int] = {status: 0 for status in SLA_STATUS_ORDER}
    if isinstance(live_sla_counts, Mapping):
        for raw_key, raw_val in live_sla_counts.items():
            parsed = _safe_non_negative_int(raw_val)
            if parsed is None:
                continue
            norm_key = _normalize_group_key(raw_key)
            if norm_key == "APPROACHING":
                norm_key = "APPROACHING_DEADLINE"
            if norm_key in mapped_counts:
                mapped_counts[norm_key] += parsed

    total = sum(mapped_counts.values())
    return [
        {
            "status": status,
            "label": SLA_STATUS_LABELS[status],
            "count": mapped_counts[status],
            "percentage": round((mapped_counts[status] / total) * 100.0, 1) if total > 0 else 0.0,
            "color": SLA_STATUS_COLOR_MAP[status],
        }
        for status in SLA_STATUS_ORDER
    ]


def prepare_mttr_series(
    mttr_map: Optional[Mapping[str, Any]],
    *,
    overall_mttr_hours: Any = None,
) -> dict[str, Any]:
    """Normalize grouped MTTR hours (filtering non-finite/negative values) + overall reference."""
    normalized_overall = _safe_finite_float(overall_mttr_hours, min_value=0.0)
    if normalized_overall is not None:
        normalized_overall = round(normalized_overall, 2)

    items: list[dict[str, Any]] = []
    if isinstance(mttr_map, Mapping):
        aggregated: dict[str, list[float]] = {}
        for raw_key, raw_val in mttr_map.items():
            numeric = _safe_finite_float(raw_val, min_value=0.0)
            if numeric is None:
                continue
            key = _normalize_group_key(raw_key)
            aggregated.setdefault(key, []).append(numeric)

        for key, values in aggregated.items():
            avg_hours = round(sum(values) / len(values), 2)
            items.append({"label": key, "mttr_hours": avg_hours})

    items.sort(key=lambda item: (-item["mttr_hours"], item["label"]))
    return {
        "overall_mttr_hours": normalized_overall,
        "items": items,
    }


def prepare_operational_analytics_summary(
    summary: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Extract sanitized operational analytics data strictly from TicketAnalyticsResponse."""
    if not isinstance(summary, Mapping):
        return {
            "total_tickets": 0,
            "open_tickets": 0,
            "high_critical_open": 0,
            "live_sla_counts": prepare_sla_health_series(None),
            "by_category": [],
            "by_priority": [],
            "by_department": [],
            "by_status": [],
            "mttr_hours": None,
            "mttr_by_category": [],
            "mttr_by_department": [],
            "has_tickets": False,
            "has_resolved_mttr": False,
        }

    total_tickets = _safe_non_negative_int(summary.get("total_tickets")) or 0
    open_tickets = _safe_non_negative_int(summary.get("open_tickets")) or 0
    high_critical_open = _safe_non_negative_int(summary.get("high_critical_open")) or 0

    sla_series = prepare_sla_health_series(
        summary.get("live_sla_counts")
        if isinstance(summary.get("live_sla_counts"), Mapping)
        else None
    )
    by_category = prepare_distribution_series(summary.get("by_category"))
    by_priority = prepare_distribution_series(
        summary.get("by_priority"),
        ordered_keys=PRIORITY_ORDER,
        include_zero_ordered=total_tickets > 0,
    )
    by_department = prepare_distribution_series(summary.get("by_department"))
    by_status = prepare_distribution_series(
        summary.get("by_status"),
        ordered_keys=STATUS_ORDER,
        include_zero_ordered=False,
    )
    mttr_cat = prepare_mttr_series(
        summary.get("mttr_by_category"),
        overall_mttr_hours=summary.get("mttr_hours"),
    )
    mttr_dept = prepare_mttr_series(
        summary.get("mttr_by_department"),
        overall_mttr_hours=summary.get("mttr_hours"),
    )
    overall_mttr = mttr_cat["overall_mttr_hours"]
    has_resolved = bool(
        overall_mttr is not None or mttr_cat["items"] or mttr_dept["items"]
    )

    return {
        "total_tickets": total_tickets,
        "open_tickets": open_tickets,
        "high_critical_open": high_critical_open,
        "live_sla_counts": sla_series,
        "by_category": by_category,
        "by_priority": by_priority,
        "by_department": by_department,
        "by_status": by_status,
        "mttr_hours": overall_mttr,
        "mttr_by_category": mttr_cat["items"],
        "mttr_by_department": mttr_dept["items"],
        "has_tickets": total_tickets > 0,
        "has_resolved_mttr": has_resolved,
    }


def build_distribution_figure(
    raw_counts: Optional[Mapping[str, Any]],
    *,
    title: str,
    x_label: str,
    ordered_keys: Optional[Sequence[str]] = None,
    include_zero_ordered: bool = False,
    color_map: Optional[Mapping[str, str]] = None,
    default_color: str = "#2563EB",
) -> go.Figure:
    """Build a Plotly bar chart for grouped ticket counts."""
    items = prepare_distribution_series(
        raw_counts,
        ordered_keys=ordered_keys,
        include_zero_ordered=include_zero_ordered,
    )
    total = sum(item["count"] for item in items)
    if not items or total == 0:
        return _build_empty_figure(title, "No ticket records available.")

    x_vals = [item["label"] for item in items]
    y_vals = [item["count"] for item in items]
    pcts = [item["percentage"] for item in items]
    bar_colors = [
        (color_map.get(label, default_color) if color_map else default_color)
        for label in x_vals
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=x_vals,
                y=y_vals,
                text=[f"{cnt} ({pct:.1f}%)" for cnt, pct in zip(y_vals, pcts)],
                textposition="outside",
                customdata=pcts,
                marker_color=bar_colors,
                hovertemplate=(
                    f"{x_label}: %{{x}}<br>"
                    "Tickets: %{y}<br>"
                    "Share: %{customdata:.1f}%<extra></extra>"
                ),
            )
        ]
    )
    max_y = max(y_vals)
    fig.update_layout(
        title=title,
        height=360,
        xaxis_title=x_label,
        yaxis_title="Ticket Count",
        yaxis={"range": [0, max(1, max_y) * 1.18], "dtick": 1 if max_y <= 10 else None},
        margin={"l": 45, "r": 25, "t": 55, "b": 45},
    )
    return fig


def build_category_distribution_figure(
    by_category: Optional[Mapping[str, Any]],
) -> go.Figure:
    """Build Tickets by Category distribution chart (BRD FR-6.2)."""
    return build_distribution_figure(
        by_category,
        title="Tickets by Category",
        x_label="Category",
        default_color="#2563EB",
    )


def build_priority_distribution_figure(
    by_priority: Optional[Mapping[str, Any]],
) -> go.Figure:
    """Build Tickets by Priority chart preserving CRITICAL -> HIGH -> MEDIUM -> LOW order."""
    has_nonzero = any(
        (_safe_non_negative_int(v) or 0) > 0
        for v in (by_priority.values() if isinstance(by_priority, Mapping) else ())
    )
    return build_distribution_figure(
        by_priority,
        title="Tickets by Priority",
        x_label="Priority",
        ordered_keys=PRIORITY_ORDER,
        include_zero_ordered=has_nonzero,
        color_map=PRIORITY_COLOR_MAP,
        default_color="#6B7280",
    )


def build_department_distribution_figure(
    by_department: Optional[Mapping[str, Any]],
) -> go.Figure:
    """Build Tickets by Department distribution chart."""
    return build_distribution_figure(
        by_department,
        title="Tickets by Department",
        x_label="Department",
        default_color="#0D9488",
    )


def build_status_distribution_figure(
    by_status: Optional[Mapping[str, Any]],
) -> go.Figure:
    """Build Tickets by Lifecycle Status distribution chart."""
    return build_distribution_figure(
        by_status,
        title="Tickets by Status",
        x_label="Lifecycle Status",
        ordered_keys=STATUS_ORDER,
        include_zero_ordered=False,
        color_map=STATUS_COLOR_MAP,
        default_color="#4B5563",
    )


def build_sla_health_figure(
    live_sla_counts: Optional[Mapping[str, Any]],
) -> go.Figure:
    """Build Live Dual-SLA Health breakdown chart in ON_TRACK -> APPROACHING -> BREACHED order."""
    sla_items = prepare_sla_health_series(live_sla_counts)
    total = sum(item["count"] for item in sla_items)
    if total == 0:
        return _build_empty_figure("Live SLA Health", "No ticket SLA records available.")

    fig = go.Figure(
        data=[
            go.Bar(
                x=[item["label"] for item in sla_items],
                y=[item["count"] for item in sla_items],
                text=[f"{item['count']} ({item['percentage']:.1f}%)" for item in sla_items],
                textposition="outside",
                customdata=[item["percentage"] for item in sla_items],
                marker_color=[item["color"] for item in sla_items],
                hovertemplate=(
                    "SLA Status: %{x}<br>"
                    "Tickets: %{y}<br>"
                    "Share: %{customdata:.1f}%<extra></extra>"
                ),
            )
        ]
    )
    max_y = max(item["count"] for item in sla_items)
    fig.update_layout(
        title="Live SLA Health",
        height=360,
        xaxis_title="SLA State",
        yaxis_title="Ticket Count",
        yaxis={"range": [0, max(1, max_y) * 1.18], "dtick": 1 if max_y <= 10 else None},
        margin={"l": 45, "r": 25, "t": 55, "b": 45},
    )
    return fig


def build_mttr_figure(
    mttr_map: Optional[Mapping[str, Any]],
    *,
    overall_mttr_hours: Any = None,
    title: str,
    x_label: str,
    bar_color: str = "#7C3AED",
) -> go.Figure:
    """Build a Mean Time to Resolution (MTTR) bar chart with optional overall MTTR reference."""
    prepared = prepare_mttr_series(mttr_map, overall_mttr_hours=overall_mttr_hours)
    items = prepared["items"]
    overall = prepared["overall_mttr_hours"]

    if not items:
        return _build_empty_figure(
            title,
            "No resolved tickets available to compute MTTR.",
        )

    x_vals = [item["label"] for item in items]
    y_vals = [item["mttr_hours"] for item in items]
    max_y = max([*y_vals, overall] if overall is not None else y_vals)

    fig = go.Figure(
        data=[
            go.Bar(
                x=x_vals,
                y=y_vals,
                text=[f"{val:.2f} hrs" for val in y_vals],
                textposition="outside",
                marker_color=bar_color,
                hovertemplate=(
                    f"{x_label}: %{{x}}<br>"
                    "Mean Time to Resolution: %{y:.2f} hrs<extra></extra>"
                ),
            )
        ]
    )

    if overall is not None:
        fig.add_hline(
            y=overall,
            line_dash="dash",
            line_color="#111827",
            annotation_text=f"Overall Avg: {overall:.2f} hrs",
            annotation_position="top right",
        )

    fig.update_layout(
        title=title,
        height=360,
        xaxis_title=x_label,
        yaxis_title="MTTR (Hours)",
        yaxis={"range": [0.0, max(1.0, max_y) * 1.2]},
        margin={"l": 45, "r": 25, "t": 60, "b": 45},
    )
    return fig


def build_mttr_by_category_figure(
    mttr_by_category: Optional[Mapping[str, Any]],
    *,
    overall_mttr_hours: Any = None,
) -> go.Figure:
    """Build MTTR by Category chart with overall MTTR reference (BRD FR-6.3)."""
    return build_mttr_figure(
        mttr_by_category,
        overall_mttr_hours=overall_mttr_hours,
        title="Mean Time to Resolution (MTTR) by Category",
        x_label="Category",
        bar_color="#7C3AED",
    )


def build_mttr_by_department_figure(
    mttr_by_department: Optional[Mapping[str, Any]],
    *,
    overall_mttr_hours: Any = None,
) -> go.Figure:
    """Build MTTR by Department chart with overall MTTR reference (SAD §8.4)."""
    return build_mttr_figure(
        mttr_by_department,
        overall_mttr_hours=overall_mttr_hours,
        title="Mean Time to Resolution (MTTR) by Department",
        x_label="Department",
        bar_color="#0F766E",
    )
