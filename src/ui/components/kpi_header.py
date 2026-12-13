"""Live Operational KPI Header component (Phase 7 Step 7.2).

Fetches metrics strictly from ``GET /api/v1/analytics/summary`` without mock or
fabricated fallback values, adhering to TicketAnalyticsResponse (BRD FR-6.1).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import streamlit as st

from src.ui.api_client import (
    APIClientError,
    APIConnectionError,
    APIForbiddenError,
    APIUnauthorizedError,
    SupportAPIClient,
)


def extract_kpi_metrics(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Extract live KPI counters from TicketAnalyticsResponse JSON."""
    if not isinstance(summary, Mapping):
        raise ValueError("Analytics summary payload must be a mapping.")

    total_tickets = int(summary.get("total_tickets") or 0)
    open_tickets = int(summary.get("open_tickets") or 0)
    high_critical_open = int(summary.get("high_critical_open") or 0)

    raw_sla = summary.get("live_sla_counts")
    sla_counts = raw_sla if isinstance(raw_sla, Mapping) else {}
    on_track_sla = int(sla_counts.get("ON_TRACK") or 0)
    approaching_sla = int(sla_counts.get("APPROACHING_DEADLINE") or 0)
    breached_sla = int(sla_counts.get("BREACHED") or 0)

    raw_mttr = summary.get("mttr_hours")
    mttr_hours: Optional[float] = float(raw_mttr) if raw_mttr is not None else None
    mttr_display = f"{mttr_hours:.2f} hrs" if mttr_hours is not None else "N/A"

    return {
        "total_tickets": total_tickets,
        "open_tickets": open_tickets,
        "high_critical_open": high_critical_open,
        "on_track_sla": on_track_sla,
        "approaching_sla": approaching_sla,
        "breached_sla": breached_sla,
        "mttr_hours": mttr_hours,
        "mttr_display": mttr_display,
        "is_empty": total_tickets == 0,
    }


def _format_kpi_error(exc: APIClientError) -> str:
    """Produce a clear non-secret error message when KPI loading fails."""
    if isinstance(exc, APIUnauthorizedError):
        return "Session unauthorized (401): Please sign in again with a valid Staff API key."
    if isinstance(exc, APIForbiddenError):
        return "Access denied (403): Staff credentials are required to load operational KPIs."
    if isinstance(exc, APIConnectionError):
        return f"Unable to load live KPIs — backend connection error: {exc.message}"
    return f"Unable to load live operational KPIs: {exc.message}"


def render_kpi_header(
    client: SupportAPIClient,
    *,
    api_key: Optional[str],
) -> Optional[dict[str, Any]]:
    """Fetch live analytics via REST and render the 6 operational KPI cards."""
    title_col, action_col = st.columns([5, 1])
    with title_col:
        st.subheader("Live Operational KPIs")
    with action_col:
        if st.button("Refresh KPIs", use_container_width=True):
            st.rerun()

    try:
        with st.spinner("Loading live operational KPIs..."):
            summary = client.get_analytics_summary(api_key=api_key)
    except APIClientError as exc:
        st.error(_format_kpi_error(exc))
        return None

    metrics = extract_kpi_metrics(summary)
    if metrics["is_empty"]:
        st.info(
            "No support tickets recorded yet. KPI cards reflect the live empty database (0 tickets)."
        )

    cols = st.columns(6)
    cols[0].metric(
        label="Total Tickets",
        value=metrics["total_tickets"],
        help="Total support tickets persisted in PostgreSQL.",
    )
    cols[1].metric(
        label="Open Tickets",
        value=metrics["open_tickets"],
        help="Tickets in active states (OPEN, ASSIGNED, IN_PROGRESS, ESCALATED).",
    )
    cols[2].metric(
        label="High / Critical Open",
        value=metrics["high_critical_open"],
        help="Active tickets prioritized as HIGH or CRITICAL.",
    )
    cols[3].metric(
        label="Approaching SLA",
        value=metrics["approaching_sla"],
        help=(
            f"Tickets at 75%–99% of elapsed SLA window. "
            f"On Track: {metrics['on_track_sla']}."
        ),
    )
    cols[4].metric(
        label="Breached SLA",
        value=metrics["breached_sla"],
        help="Tickets whose Response or Resolution SLA exceeded 100%.",
    )
    cols[5].metric(
        label="Avg MTTR",
        value=metrics["mttr_display"],
        help="Mean Time to Resolution across resolved tickets (hours).",
    )

    return summary
