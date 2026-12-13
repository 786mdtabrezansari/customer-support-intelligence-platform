"""ML Model Benchmarks Dashboard UI component (Phase 7 Step 7.5.2).

Strictly adheres to ADR 0006: communicates with FastAPI exclusively through
``SupportAPIClient.get_ml_benchmarks()`` (``GET /api/v1/ml/benchmarks``) and
delegates normalization and Plotly figure construction to
``src.ui.components.analytics_logic``. Never accesses local model artifacts,
database records, backend schemas, ML modules, or sentiment metrics.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

import streamlit as st

from src.ui.api_client import (
    APIClientError,
    APIConnectionError,
    APIForbiddenError,
    APIRateLimitError,
    APIServerError,
    APIUnauthorizedError,
    SupportAPIClient,
)
from src.ui.components.analytics_logic import (
    build_benchmark_comparison_df,
    build_benchmark_metric_figure,
    build_confusion_matrix_figure,
    get_best_benchmark_model,
    normalize_benchmark_rows,
)
from src.ui.components.sidebar import get_api_client
from src.ui.state import init_session_state, is_authenticated

_BENCHMARKS_CACHE_KEY: str = "_benchmarks_payload_cache"
_BENCHMARKS_ERROR_KEY: str = "_benchmarks_last_error"


def _format_benchmarks_error(exc: APIClientError) -> str:
    """Format REST errors safely without leaking credentials or internal secrets."""
    if isinstance(exc, APIUnauthorizedError):
        return (
            "Authentication failed (401): Please sign in again with a valid "
            "Agent or Supervisor API key."
        )
    if isinstance(exc, APIForbiddenError):
        return (
            "Access denied (403): Insufficient role permissions to load "
            "ML model benchmarks."
        )
    if isinstance(exc, APIRateLimitError):
        retry_note = f" Retry after {int(exc.retry_after)}s." if exc.retry_after else ""
        return f"Rate limit exceeded (429).{retry_note}"
    if isinstance(exc, APIConnectionError):
        return f"Unable to reach FastAPI backend to load benchmarks: {exc.message}"
    if isinstance(exc, APIServerError):
        return f"Backend server error ({exc.status_code}) while loading benchmarks: {exc.message}"
    return f"Failed to load ML model benchmarks: {exc.message}"


def _format_metric_display(value: Any) -> str:
    """Format a bounded classification metric to 4 decimals or 'N/A'."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.4f}"
    return "N/A"


def _render_offline_retraining_notice() -> None:
    """Display clear offline CLI retraining instructions distinct from Refresh."""
    st.info(
        "**Offline Model Retraining & Benchmark Seeding**\n\n"
        "Refreshing benchmarks reloads persisted evaluation metrics from "
        "`GET /api/v1/ml/benchmarks` and **does not** retrain models.\n\n"
        "To retrain models offline:\n"
        "```bash\n"
        "python -m src.ml.train\n"
        "```\n"
        "Then refresh persisted benchmark results:\n"
        "```bash\n"
        "python -m src.database.seed\n"
        "```"
    )


def _render_task_benchmark_section(
    payload: Mapping[str, Any],
    *,
    task_name: str,
    section_title: str,
    section_caption: str,
) -> dict[str, Any]:
    """Render best-model banner, comparison table, metric chart, and confusion matrix."""
    st.subheader(section_title)
    st.caption(section_caption)

    rows = normalize_benchmark_rows(payload, task_name)
    if not rows:
        st.info(
            f"No {task_name} model benchmark records found. Seed persisted metrics with "
            "`python -m src.database.seed` and click **Refresh Benchmarks**."
        )
        return {"count": 0, "best_model": None, "selected_model": None}

    best_row = get_best_benchmark_model(payload, task_name)
    if best_row is not None:
        st.success(
            f"Selected Best {task_name.title()} Model: **{best_row['model_name']}** · "
            f"F1-Score (Macro): **{_format_metric_display(best_row.get('f1_macro'))}** · "
            f"Accuracy: **{_format_metric_display(best_row.get('accuracy'))}** · "
            f"Trained At: `{best_row.get('trained_at_display', 'N/A')}`"
        )

    comparison_df = build_benchmark_comparison_df(rows)
    st.dataframe(
        comparison_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
            "Precision (Macro)": st.column_config.NumberColumn(
                "Precision (Macro)", format="%.4f"
            ),
            "Recall (Macro)": st.column_config.NumberColumn("Recall (Macro)", format="%.4f"),
            "F1-Score (Macro)": st.column_config.NumberColumn(
                "F1-Score (Macro)", format="%.4f"
            ),
        },
    )

    metric_fig = build_benchmark_metric_figure(rows, task_name=task_name)
    st.plotly_chart(
        metric_fig,
        width="stretch",
        key=f"_benchmarks_{task_name}_metric_chart",
    )

    model_options = [str(row["model_name"]) for row in rows]
    best_name = best_row["model_name"] if best_row is not None else model_options[0]
    default_index = model_options.index(best_name) if best_name in model_options else 0

    select_key = f"benchmarks_selected_model_{task_name}"
    existing_choice = st.session_state.get(select_key)
    if existing_choice is not None and existing_choice not in model_options:
        st.session_state.pop(select_key, None)

    selected_model_name = st.selectbox(
        f"Confusion Matrix Model ({task_name.title()})",
        options=model_options,
        index=default_index,
        key=select_key,
        help="Defaults to the selected best-performing model for this classification task.",
    )

    selected_row = next(
        (row for row in rows if row["model_name"] == selected_model_name),
        rows[default_index],
    )
    cm_info = selected_row.get("confusion_matrix")
    if not isinstance(cm_info, Mapping) or not cm_info.get("valid"):
        err_detail = (
            cm_info.get("error")
            if isinstance(cm_info, Mapping) and cm_info.get("error")
            else f"Confusion matrix unavailable for {selected_model_name}."
        )
        st.warning(str(err_detail))

    cm_fig = build_confusion_matrix_figure(
        cm_info,
        model_name=str(selected_model_name),
        task_name=task_name,
    )
    st.plotly_chart(
        cm_fig,
        width="stretch",
        key=f"_benchmarks_{task_name}_confusion_matrix_chart",
    )

    return {
        "count": len(rows),
        "best_model": best_name,
        "selected_model": selected_model_name,
    }


def render_model_benchmarks_view(
    *,
    client_factory: Optional[Callable[[], SupportAPIClient]] = None,
) -> dict[str, Any]:
    """Render the authenticated ML Model Benchmarks dashboard (Step 7.5.2)."""
    init_session_state()

    header_col, refresh_col = st.columns([4, 1])
    with header_col:
        st.header("ML Model Benchmarks")
        st.caption(
            "Persisted Category & Priority classification evaluation metrics "
            "(`GET /api/v1/ml/benchmarks`)."
        )

    if not is_authenticated():
        with refresh_col:
            st.button(
                "Refresh Benchmarks",
                key="_benchmarks_refresh_btn_disabled",
                disabled=True,
                width="stretch",
            )
        st.warning(
            "Staff authentication is required to view persisted ML model benchmarks."
        )
        return {
            "authenticated": False,
            "loaded": False,
            "from_cache": False,
            "category_count": 0,
            "priority_count": 0,
            "error": "unauthenticated",
        }

    with refresh_col:
        refresh_clicked = st.button(
            "Refresh Benchmarks",
            key="_benchmarks_refresh_btn",
            type="secondary",
            width="stretch",
            help="Reload persisted benchmark metrics from the backend (does not retrain models).",
        )
    st.caption(
        "Refresh reloads persisted metrics from PostgreSQL and does **not** retrain models."
    )

    _render_offline_retraining_notice()

    factory = client_factory or get_api_client
    api_key = str(st.session_state.get("ui_api_key") or "").strip() or None
    cache_scope = str(st.session_state.get("ui_api_base_url") or "")
    cached_entry = st.session_state.get(_BENCHMARKS_CACHE_KEY)

    has_valid_cache = (
        not refresh_clicked
        and isinstance(cached_entry, Mapping)
        and cached_entry.get("scope") == cache_scope
        and isinstance(cached_entry.get("payload"), Mapping)
    )

    payload: Optional[Mapping[str, Any]] = None
    from_cache = False

    if has_valid_cache:
        payload = cached_entry["payload"]  # type: ignore[index]
        from_cache = True
    else:
        try:
            with st.spinner("Loading persisted ML model benchmarks..."):
                with factory() as client:
                    fetched = client.get_ml_benchmarks(api_key=api_key)
        except APIClientError as exc:
            err_msg = _format_benchmarks_error(exc)
            st.session_state.pop(_BENCHMARKS_CACHE_KEY, None)
            st.session_state[_BENCHMARKS_ERROR_KEY] = err_msg
            st.error(err_msg)
            return {
                "authenticated": True,
                "loaded": False,
                "from_cache": False,
                "category_count": 0,
                "priority_count": 0,
                "error": err_msg,
            }

        if not isinstance(fetched, Mapping):
            err_msg = "Received an unexpected response format from /api/v1/ml/benchmarks."
            st.session_state.pop(_BENCHMARKS_CACHE_KEY, None)
            st.session_state[_BENCHMARKS_ERROR_KEY] = err_msg
            st.error(err_msg)
            return {
                "authenticated": True,
                "loaded": False,
                "from_cache": False,
                "category_count": 0,
                "priority_count": 0,
                "error": err_msg,
            }

        payload = dict(fetched)
        st.session_state[_BENCHMARKS_CACHE_KEY] = {
            "scope": cache_scope,
            "payload": payload,
        }
        st.session_state.pop(_BENCHMARKS_ERROR_KEY, None)

    cat_summary = _render_task_benchmark_section(
        payload,
        task_name="category",
        section_title="Category Classification",
        section_caption=(
            "Candidate evaluation across LogisticRegression, MultinomialNB, "
            "CalibratedLinearSVC, and RandomForest."
        ),
    )
    st.divider()
    prio_summary = _render_task_benchmark_section(
        payload,
        task_name="priority",
        section_title="Priority Classification",
        section_caption=(
            "Urgency classifier comparison across CRITICAL, HIGH, MEDIUM, and LOW classes."
        ),
    )

    return {
        "authenticated": True,
        "loaded": True,
        "from_cache": from_cache,
        "category_count": cat_summary["count"],
        "priority_count": prio_summary["count"],
        "best_category_model": cat_summary["best_model"],
        "best_priority_model": prio_summary["best_model"],
        "error": None,
    }
