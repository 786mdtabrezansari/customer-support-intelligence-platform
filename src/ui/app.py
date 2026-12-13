"""Streamlit Application Entry Point (Phase 7 Steps 7.2–7.5).

Run locally from project root:
    streamlit run src/ui/app.py

Strict ADR 0006 compliance: communicates with FastAPI strictly through
``SupportAPIClient`` over HTTP/REST and never imports ``src.database``,
``src.services``, or ``src.ml``.
"""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.ui.components import sidebar as sidebar_component
from src.ui.components.agent_workbench import render_agent_workbench_view
from src.ui.components.customer_portal import (
    render_submit_ticket_view,
    render_track_ticket_status_view,
)
from src.ui.components.kpi_header import render_kpi_header
from src.ui.components.model_benchmarks import render_model_benchmarks_view
from src.ui.components.operational_analytics import render_operational_analytics_view
from src.ui.state import init_session_state


def main() -> None:
    """Configure and render the Streamlit dashboard shell."""
    st.set_page_config(
        page_title="Customer Support Intelligence Platform",
        page_icon="🎫",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()

    sidebar_state = sidebar_component.render_sidebar()
    authenticated = bool(sidebar_state["authenticated"])
    supervisor = bool(sidebar_state["supervisor"])

    header_col, role_col = st.columns([4, 1])
    with header_col:
        st.title("Customer Support Intelligence Platform")
        st.caption(
            "Multi-Channel Ticket Triage, Dynamic O(1) SLA Monitoring & Operational Analytics"
        )
    with role_col:
        if authenticated:
            badge_text = "Supervisor View" if supervisor else "Support Agent View"
            st.success(f"**{badge_text}**")
        else:
            st.info("**Customer Portal**")

    st.divider()

    analytics_summary = None
    if authenticated:
        api_key = st.session_state.get("ui_api_key") or None
        with sidebar_component.get_api_client() as client:
            analytics_summary = render_kpi_header(client, api_key=api_key)
        st.divider()
    else:
        st.info(
            "Sign in via the sidebar with a valid Staff API key to load live "
            "operational KPIs and access the Agent Workbench, ML Benchmarks, and Analytics."
        )

    nav_tabs = sidebar_component.get_navigation_tabs(
        authenticated=authenticated,
        supervisor=supervisor,
    )
    rendered_tabs = st.tabs([tab["title"] for tab in nav_tabs])
    for st_tab, tab_meta in zip(rendered_tabs, nav_tabs):
        with st_tab:
            if tab_meta["id"] == "customer_intake":
                render_submit_ticket_view(
                    client_factory=sidebar_component.get_api_client
                )
            elif tab_meta["id"] == "customer_status":
                render_track_ticket_status_view(
                    client_factory=sidebar_component.get_api_client
                )
            elif tab_meta["id"] == "submit_ticket":
                sub_submit, sub_status = st.tabs(
                    ["Submit Ticket", "Track Ticket Status"]
                )
                with sub_submit:
                    render_submit_ticket_view(
                        client_factory=sidebar_component.get_api_client
                    )
                with sub_status:
                    render_track_ticket_status_view(
                        client_factory=sidebar_component.get_api_client
                    )
            elif tab_meta["id"] == "agent_workbench":
                if authenticated:
                    render_agent_workbench_view(
                        client_factory=sidebar_component.get_api_client
                    )
                else:
                    st.warning("Staff authentication is required to access the Agent Workbench.")
            elif tab_meta["id"] == "model_benchmarks":
                if authenticated:
                    render_model_benchmarks_view(
                        client_factory=sidebar_component.get_api_client
                    )
                else:
                    st.warning("Staff authentication is required to view persisted ML model benchmarks.")
            elif tab_meta["id"] == "operational_analytics":
                if authenticated:
                    render_operational_analytics_view(
                        summary=analytics_summary,
                        client_factory=sidebar_component.get_api_client,
                    )
                else:
                    st.warning("Staff authentication is required to view operational analytics.")


if __name__ == "__main__":
    main()
