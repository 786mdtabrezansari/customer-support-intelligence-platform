"""Operational Analytics Dashboard UI component (Phase 7 Step 7.5.3).

Strictly adheres to ADR 0006: consumes ``GET /api/v1/analytics/summary``
exclusively via ``SupportAPIClient.get_analytics_summary()`` (or reuses the
already-fetched summary passed by callers such as ``render_kpi_header()``)
and delegates normalization and Plotly figure construction to
``src.ui.components.analytics_logic``. Never accesses database records,
backend services, or sentiment metrics.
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
    build_category_distribution_figure,
    build_department_distribution_figure,
    build_mttr_by_category_figure,
    build_mttr_by_department_figure,
    build_priority_distribution_figure,
    build_sla_health_figure,
    build_status_distribution_figure,
    prepare_operational_analytics_summary,
)
from src.ui.components.sidebar import get_api_client
from src.ui.state import init_session_state, is_authenticated


def _format_analytics_error(exc: APIClientError) -> str:
    """Format REST errors safely without leaking API keys or internal secrets."""
    if isinstance(exc, APIUnauthorizedError):
        return (
            "Authentication failed (401): Please sign in again with a valid "
            "Agent or Supervisor API key."
        )
    if isinstance(exc, APIForbiddenError):
        return (
            "Access denied (403): Insufficient role permissions to load "
            "operational analytics."
        )
    if isinstance(exc, APIRateLimitError):
        retry_note = f" Retry after {int(exc.retry_after)}s." if exc.retry_after else ""
        return f"Rate limit exceeded (429).{retry_note}"
    if isinstance(exc, APIConnectionError):
        return f"Unable to reach FastAPI backend to load analytics: {exc.message}"
    if isinstance(exc, APIServerError):
        return f"Backend server error ({exc.status_code}) while loading analytics: {exc.message}"
    return f"Failed to load operational analytics: {exc.message}"


def render_operational_analytics_view(
    *,
    summary: Optional[Mapping[str, Any]] = None,
    client_factory: Optional[Callable[[], SupportAPIClient]] = None,
) -> dict[str, Any]:
    """Render the authenticated Operational Analytics dashboard (Step 7.5.3)."""
    init_session_state()

    header_col, refresh_col = st.columns([4, 1])
    with header_col:
        st.header("Operational Analytics")
        st.caption(
            "Category, priority, department, status, live dual-SLA health, and "
            "MTTR operational metrics (`GET /api/v1/analytics/summary`)."
        )

    if not is_authenticated():
        with refresh_col:
            st.button(
                "Refresh Analytics",
                key="_analytics_refresh_btn_disabled",
                disabled=True,
                width="stretch",
            )
        st.warning(
            "Staff authentication is required to view operational analytics."
        )
        return {
            "authenticated": False,
            "loaded": False,
            "reused_summary": False,
            "refreshed": False,
            "is_empty": False,
            "error": "unauthenticated",
        }

    with refresh_col:
        refresh_clicked = st.button(
            "Refresh Analytics",
            key="_analytics_refresh_btn",
            type="secondary",
            width="stretch",
            help="Fetch fresh operational metrics from GET /api/v1/analytics/summary.",
        )

    payload: Optional[Mapping[str, Any]] = None
    reused_summary = False
    refreshed = False

    if not refresh_clicked and summary is not None:
        if not isinstance(summary, Mapping):
            err_msg = "Received an unexpected analytics summary payload format."
            st.error(err_msg)
            return {
                "authenticated": True,
                "loaded": False,
                "reused_summary": False,
                "refreshed": False,
                "is_empty": False,
                "error": err_msg,
            }
        payload = summary
        reused_summary = True
    else:
        factory = client_factory or get_api_client
        api_key = str(st.session_state.get("ui_api_key") or "").strip() or None
        spinner_text = (
            "Refreshing operational analytics..."
            if refresh_clicked
            else "Loading operational analytics..."
        )
        try:
            with st.spinner(spinner_text):
                with factory() as client:
                    fetched = client.get_analytics_summary(api_key=api_key)
        except APIClientError as exc:
            err_msg = _format_analytics_error(exc)
            st.error(err_msg)
            return {
                "authenticated": True,
                "loaded": False,
                "reused_summary": False,
                "refreshed": refresh_clicked,
                "is_empty": False,
                "error": err_msg,
            }

        if not isinstance(fetched, Mapping):
            err_msg = "Received an unexpected response format from /api/v1/analytics/summary."
            st.error(err_msg)
            return {
                "authenticated": True,
                "loaded": False,
                "reused_summary": False,
                "refreshed": refresh_clicked,
                "is_empty": False,
                "error": err_msg,
            }

        payload = dict(fetched)
        refreshed = refresh_clicked

    normalized = prepare_operational_analytics_summary(payload)
    has_any_distribution = any(
        bool(normalized[key])
        for key in ("by_category", "by_priority", "by_department", "by_status")
    )
    has_any_sla = any(item["count"] > 0 for item in normalized["live_sla_counts"])
    has_any_mttr = bool(normalized["has_resolved_mttr"])

    if len(payload) == 0 or (
        normalized["total_tickets"] == 0
        and not has_any_distribution
        and not has_any_sla
        and not has_any_mttr
    ):
        st.info(
            "No operational ticket data recorded yet (0 tickets). Category, priority, "
            "department, status, SLA health, and MTTR charts will appear after tickets are submitted."
        )
        return {
            "authenticated": True,
            "loaded": True,
            "reused_summary": reused_summary,
            "refreshed": refreshed,
            "is_empty": True,
            "error": None,
        }

    st.caption(
        f"Snapshot: **{normalized['total_tickets']}** total tickets · "
        f"**{normalized['open_tickets']}** open · "
        f"**{normalized['high_critical_open']}** High/Critical open"
    )

    charts_rendered = 0

    # 1 & 2. Tickets by Category & Tickets by Priority
    st.subheader("Ticket Volume Distributions")
    cat_col, prio_col = st.columns(2)
    with cat_col:
        if normalized["by_category"]:
            st.plotly_chart(
                build_category_distribution_figure(payload.get("by_category")),
                width="stretch",
                key="_analytics_category_chart",
            )
            charts_rendered += 1
        else:
            st.info("No category distribution data available.")

    with prio_col:
        if any(item["count"] > 0 for item in normalized["by_priority"]):
            st.plotly_chart(
                build_priority_distribution_figure(payload.get("by_priority")),
                width="stretch",
                key="_analytics_priority_chart",
            )
            charts_rendered += 1
        else:
            st.info("No priority distribution data available.")

    # 3 & 4. Tickets by Department & Tickets by Status
    dept_col, status_col = st.columns(2)
    with dept_col:
        if normalized["by_department"]:
            st.plotly_chart(
                build_department_distribution_figure(payload.get("by_department")),
                width="stretch",
                key="_analytics_department_chart",
            )
            charts_rendered += 1
        else:
            st.info("No department distribution data available.")

    with status_col:
        if normalized["by_status"]:
            st.plotly_chart(
                build_status_distribution_figure(payload.get("by_status")),
                width="stretch",
                key="_analytics_status_chart",
            )
            charts_rendered += 1
        else:
            st.info("No lifecycle status distribution data available.")

    st.divider()

    # 5. Live SLA Health
    st.subheader("Live SLA Health")
    if has_any_sla:
        sla_summary_text = " · ".join(
            f"{item['label']}: **{item['count']}** ({item['percentage']:.1f}%)"
            for item in normalized["live_sla_counts"]
        )
        st.caption(sla_summary_text)
        st.plotly_chart(
            build_sla_health_figure(payload.get("live_sla_counts")),
            width="stretch",
            key="_analytics_sla_health_chart",
        )
        charts_rendered += 1
    else:
        st.info("No live SLA tracking data available.")

    st.divider()

    # 6. Mean Time to Resolution (MTTR)
    st.subheader("Resolution Performance (MTTR)")
    overall_mttr = normalized["mttr_hours"]
    if overall_mttr is not None:
        st.caption(
            f"Overall Mean Time to Resolution (MTTR) reference: "
            f"**{overall_mttr:.2f} hrs** across resolved tickets."
        )
    else:
        st.info(
            "Overall MTTR is unavailable (no resolved tickets with valid resolution timestamps)."
        )

    mttr_cat_col, mttr_dept_col = st.columns(2)
    with mttr_cat_col:
        if normalized["mttr_by_category"]:
            st.plotly_chart(
                build_mttr_by_category_figure(
                    payload.get("mttr_by_category"),
                    overall_mttr_hours=overall_mttr,
                ),
                width="stretch",
                key="_analytics_mttr_category_chart",
            )
            charts_rendered += 1
        else:
            st.info("No resolved tickets available to compute MTTR by category.")

    with mttr_dept_col:
        if normalized["mttr_by_department"]:
            st.plotly_chart(
                build_mttr_by_department_figure(
                    payload.get("mttr_by_department"),
                    overall_mttr_hours=overall_mttr,
                ),
                width="stretch",
                key="_analytics_mttr_department_chart",
            )
            charts_rendered += 1
        else:
            st.info("No resolved tickets available to compute MTTR by department.")

    return {
        "authenticated": True,
        "loaded": True,
        "reused_summary": reused_summary,
        "refreshed": refreshed,
        "is_empty": False,
        "charts_rendered": charts_rendered,
        "error": None,
    }
