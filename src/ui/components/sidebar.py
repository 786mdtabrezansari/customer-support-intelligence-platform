"""Reusable sidebar, backend health indicator, and staff auth UI (Phase 7 Step 7.2).

Follows ADR 0006: communicates with FastAPI exclusively via SupportAPIClient
and stores authentication state only in server-side st.session_state.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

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
from src.ui.state import (
    ROLE_AGENT,
    ROLE_SUPERVISOR,
    init_session_state,
    is_authenticated,
    is_supervisor_view,
    sign_in_staff,
    sign_out_staff,
    update_api_base_url,
)

_PASSWORD_WIDGET_KEY: str = "_staff_api_key_widget"


def get_api_client(base_url: Optional[str] = None) -> SupportAPIClient:
    """Create a SupportAPIClient targeting the configured backend REST URL."""
    target_url = base_url or st.session_state.get("ui_api_base_url")
    return SupportAPIClient(base_url=target_url)


def format_health_summary(
    health_payload: Optional[Mapping[str, Any]],
    error_message: Optional[str] = None,
) -> dict[str, str]:
    """Build display-ready backend connectivity status without fabricating state."""
    if error_message:
        return {
            "tone": "error",
            "headline": "Backend Unreachable",
            "detail": error_message,
        }
    if not isinstance(health_payload, Mapping):
        return {
            "tone": "warning",
            "headline": "Backend Status Unknown",
            "detail": "Health check returned no payload.",
        }

    status = str(health_payload.get("status", "degraded")).lower()
    db_ok = bool(health_payload.get("database_connected", False))
    models_ok = bool(health_payload.get("models_loaded", False))
    env = str(health_payload.get("environment", "unknown"))
    version = str(health_payload.get("api_version", ""))
    version_part = f" v{version}" if version else ""

    if status == "ok" and db_ok and models_ok:
        return {
            "tone": "success",
            "headline": f"API Online{version_part} ({env})",
            "detail": "PostgreSQL connected · ML models loaded",
        }
    return {
        "tone": "warning",
        "headline": f"API Degraded{version_part} ({env})",
        "detail": (
            f"Database: {'connected' if db_ok else 'disconnected'} · "
            f"ML models: {'loaded' if models_ok else 'not loaded'}"
        ),
    }


def get_navigation_tabs(*, authenticated: bool, supervisor: bool) -> list[dict[str, str]]:
    """Return role-appropriate navigation tabs aligned with SAD Section 8."""
    if not authenticated:
        return [
            {
                "id": "customer_intake",
                "title": "Submit Ticket",
                "step_label": "Step 7.3",
                "description": (
                    "Public customer support intake portal (`POST /api/v1/tickets`)."
                ),
            },
            {
                "id": "customer_status",
                "title": "Track Ticket Status",
                "step_label": "Step 7.3",
                "description": (
                    "Sanitized customer ticket lookup (`POST /api/v1/tickets/status`)."
                ),
            },
        ]

    workbench_desc = (
        "Supervisor queue controls: assign agents, override priority, escalate, "
        "reply, resolve, close, and inspect AI summaries."
        if supervisor
        else "Agent queue controls: filter tickets, inspect live SLA timers, "
        "reply, review AI summaries/drafts, escalate, resolve, and close."
    )
    return [
        {
            "id": "submit_ticket",
            "title": "Submit Ticket",
            "step_label": "Step 7.3",
            "description": "Multi-channel ticket intake and customer status tracking.",
        },
        {
            "id": "agent_workbench",
            "title": "Agent Workbench",
            "step_label": "Step 7.4",
            "description": workbench_desc,
        },
        {
            "id": "model_benchmarks",
            "title": "Model Benchmarks",
            "step_label": "Step 7.5",
            "description": (
                "Category and Priority classifier evaluation metrics & confusion matrices "
                "(`GET /api/v1/ml/benchmarks`)."
            ),
        },
        {
            "id": "operational_analytics",
            "title": "Operational Analytics",
            "step_label": "Step 7.5",
            "description": (
                "Category/Priority breakdowns and MTTR performance charts "
                "(`GET /api/v1/analytics/summary`)."
            ),
        },
    ]


def _format_auth_error(exc: APIClientError) -> str:
    """Map REST auth exceptions to clear user-facing errors without leaking secrets."""
    if isinstance(exc, APIUnauthorizedError):
        return "Authentication failed (401): Invalid or missing API key."
    if isinstance(exc, APIForbiddenError):
        return "Access denied (403): Insufficient role permissions for this operation."
    if isinstance(exc, APIRateLimitError):
        retry_note = f" Retry after {int(exc.retry_after)}s." if exc.retry_after else ""
        return f"Rate limit exceeded (429).{retry_note}"
    if isinstance(exc, APIConnectionError):
        return f"Unable to reach FastAPI backend ({exc.message})."
    if isinstance(exc, APIServerError):
        return f"Backend server error ({exc.status_code}): {exc.message}"
    return exc.message


def render_sidebar() -> dict[str, Any]:
    """Render the reusable sidebar for connection status, URL config, and auth."""
    init_session_state()

    with st.sidebar:
        st.header("Support Intelligence")
        st.caption("Decoupled Streamlit Console (ADR 0006 REST Client)")

        # 1. Backend Base URL Configuration
        st.subheader("Backend Connection")
        current_url = str(st.session_state["ui_api_base_url"])
        url_input = st.text_input(
            "FastAPI Base URL",
            value=current_url,
            help="HTTP/HTTPS URL of the running FastAPI service (e.g. http://127.0.0.1:8000).",
        )
        if url_input.strip() != current_url:
            try:
                updated_url = update_api_base_url(url_input)
                st.caption(f"Active endpoint: `{updated_url}`")
            except ValueError as exc:
                st.error(str(exc))

        # 2. Live /health Probe
        health_payload: Optional[dict[str, Any]] = None
        health_error: Optional[str] = None
        with get_api_client() as client:
            try:
                health_payload = client.health()
            except APIClientError as exc:
                health_error = exc.message

        health_info = format_health_summary(health_payload, health_error)
        if health_info["tone"] == "success":
            st.success(f"{health_info['headline']}\n\n{health_info['detail']}")
        elif health_info["tone"] == "warning":
            st.warning(f"{health_info['headline']}\n\n{health_info['detail']}")
        else:
            st.error(f"{health_info['headline']}\n\n{health_info['detail']}")

        st.divider()

        # 3. Staff Authentication Panel (Server-side Session State)
        st.subheader("Staff Access")
        if is_authenticated():
            role_label = "Supervisor" if is_supervisor_view() else "Support Agent"
            staff_name = str(st.session_state.get("ui_staff_name") or role_label)
            st.success(f"Signed in as **{staff_name}**\n\nRole View: **{role_label}**")
            st.caption(
                "API key is held only in server-side Streamlit session memory "
                "and validated by FastAPI RBAC on every request."
            )
            if st.button("Sign Out", use_container_width=True, type="secondary"):
                sign_out_staff()
                st.session_state.pop(_PASSWORD_WIDGET_KEY, None)
                st.session_state.pop("ui_last_created_ticket", None)
                st.rerun()
        else:
            with st.form("staff_sign_in_form", clear_on_submit=True):
                selected_role = st.selectbox(
                    "Role View",
                    options=[ROLE_AGENT, ROLE_SUPERVISOR],
                    format_func=lambda r: (
                        "Supervisor" if r == ROLE_SUPERVISOR else "Support Agent"
                    ),
                    help=(
                        "Select your UI role view. Backend API permissions are enforced "
                        "server-side by your X-API-Key."
                    ),
                )
                staff_name_input = st.text_input(
                    "Display Name (optional)",
                    placeholder="e.g. Priya Sharma",
                )
                api_key_input = st.text_input(
                    "Staff API Key",
                    type="password",
                    key=_PASSWORD_WIDGET_KEY,
                    placeholder="Enter AGENT_API_KEY or SUPERVISOR_API_KEY",
                )
                submitted = st.form_submit_button("Sign In", use_container_width=True)

            if submitted:
                with get_api_client() as client:
                    try:
                        sign_in_staff(
                            client,
                            api_key=api_key_input,
                            role=selected_role,
                            staff_name=staff_name_input,
                        )
                    except APIClientError as exc:
                        st.error(_format_auth_error(exc))
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        st.rerun()

            st.caption(
                "Sign in verifies your X-API-Key against `/api/v1/analytics/summary`. "
                "Unauthenticated visitors can use the public Customer Portal."
            )

    return {
        "health": health_payload,
        "health_error": health_error,
        "authenticated": is_authenticated(),
        "supervisor": is_supervisor_view(),
    }
