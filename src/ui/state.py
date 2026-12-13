"""Server-side Streamlit session state helpers for the UI (Phase 7 Step 7.1).

Streamlit ``st.session_state`` lives server-side in Streamlit process memory per
active WebSocket session (not in browser storage). Staff sign-in validates the
submitted ``X-API-Key`` against the FastAPI backend before marking the session
authenticated. Because the current backend exposes no dedicated role-identity
endpoint, ``ui_role`` tracks the selected Agent/Supervisor UI view while the
backend enforces real API-key authorization on every protected request.
"""

from __future__ import annotations

from typing import Any, MutableMapping, Optional

import streamlit as st

from src.ui.api_client import (
    APIClientError,
    SupportAPIClient,
    normalize_api_base_url,
    resolve_default_api_base_url,
)

ROLE_AGENT: str = "AGENT"
ROLE_SUPERVISOR: str = "SUPERVISOR"
ALLOWED_STAFF_ROLES: tuple[str, ...] = (ROLE_AGENT, ROLE_SUPERVISOR)

DEFAULT_WORKBENCH_FILTERS: dict[str, Any] = {
    "status": None,
    "priority": None,
    "department": None,
    "sla_status": None,
    "requires_human_review": None,
    "customer_id": None,
    "assigned_to": None,
    "search": "",
    "limit": 25,
    "offset": 0,
}


def _resolve_state(
    state: Optional[MutableMapping[str, Any]] = None,
) -> MutableMapping[str, Any]:
    """Return injected state mapping for tests or live st.session_state."""
    return st.session_state if state is None else state


def init_session_state(
    state: Optional[MutableMapping[str, Any]] = None,
) -> MutableMapping[str, Any]:
    """Initialize required UI session-state keys idempotently."""
    target = _resolve_state(state)
    defaults: dict[str, Any] = {
        "ui_api_base_url": resolve_default_api_base_url(),
        "ui_is_authenticated": False,
        "ui_role": ROLE_AGENT,
        "ui_api_key": "",
        "ui_staff_name": "",
        "ui_selected_ticket": None,
        "ui_workbench_filters": dict(DEFAULT_WORKBENCH_FILTERS),
        "ui_llm_drafts": {},
        "ui_last_customer_status": None,
    }
    for key, value in defaults.items():
        if key not in target:
            target[key] = value

    existing_filters = target.get("ui_workbench_filters")
    if not isinstance(existing_filters, dict):
        target["ui_workbench_filters"] = dict(DEFAULT_WORKBENCH_FILTERS)
    else:
        for filter_key, filter_default in DEFAULT_WORKBENCH_FILTERS.items():
            existing_filters.setdefault(filter_key, filter_default)
    return target


def sign_in_staff(
    client: SupportAPIClient,
    *,
    api_key: str,
    role: str = ROLE_AGENT,
    staff_name: str = "",
    state: Optional[MutableMapping[str, Any]] = None,
) -> dict[str, Any]:
    """Validate an API key via the backend before granting staff UI access.

    Calls ``GET /api/v1/analytics/summary`` through ``client`` with the
    submitted ``api_key``. Only when the backend returns HTTP 200 is
    ``ui_is_authenticated`` set to ``True``. Any ``APIClientError`` (such as
    401 Unauthorized or connection timeout) clears auth fields and re-raises.
    """
    target = init_session_state(state)
    normalized_role = role.strip().upper() if isinstance(role, str) else ""
    if normalized_role not in ALLOWED_STAFF_ROLES:
        raise ValueError(
            f"Unsupported staff role {role!r}; expected one of {ALLOWED_STAFF_ROLES}."
        )
    if not isinstance(api_key, str):
        raise ValueError("api_key must be a string.")
    cleaned_key = api_key.strip()
    probe_key: Optional[str] = cleaned_key if cleaned_key else None

    try:
        summary = client.get_analytics_summary(api_key=probe_key)
    except APIClientError:
        target["ui_is_authenticated"] = False
        target["ui_api_key"] = ""
        target["ui_staff_name"] = ""
        target["ui_role"] = ROLE_AGENT
        raise

    default_name = "Supervisor" if normalized_role == ROLE_SUPERVISOR else "Support Agent"
    target["ui_is_authenticated"] = True
    target["ui_role"] = normalized_role
    target["ui_api_key"] = cleaned_key
    target["ui_staff_name"] = staff_name.strip() or default_name
    return summary


def sign_out_staff(
    state: Optional[MutableMapping[str, Any]] = None,
) -> MutableMapping[str, Any]:
    """Clear sensitive staff session state while keeping ui_api_base_url."""
    target = init_session_state(state)
    preserved_url = target.get("ui_api_base_url") or resolve_default_api_base_url()
    target["ui_api_base_url"] = normalize_api_base_url(str(preserved_url))
    target["ui_is_authenticated"] = False
    target["ui_role"] = ROLE_AGENT
    target["ui_api_key"] = ""
    target["ui_staff_name"] = ""
    target["ui_selected_ticket"] = None
    target["ui_workbench_filters"] = dict(DEFAULT_WORKBENCH_FILTERS)
    target["ui_llm_drafts"] = {}
    target["ui_last_customer_status"] = None
    if "ui_selected_ticket_detail" in target:
        target["ui_selected_ticket_detail"] = None
    for transient_key in [
        k
        for k in list(target.keys())
        if isinstance(k, str)
        and k.startswith(
            (
                "_workbench_",
                "workbench_reply_",
                "workbench_lifecycle_",
                "_benchmarks_",
                "benchmarks_",
                "ui_ml_benchmarks",
                "_analytics_",
                "analytics_",
                "ui_operational_analytics",
            )
        )
    ]:
        target.pop(transient_key, None)
    return target


def update_api_base_url(
    new_url: str,
    *,
    state: Optional[MutableMapping[str, Any]] = None,
) -> str:
    """Validate and store a new backend base URL in session state."""
    target = init_session_state(state)
    normalized = normalize_api_base_url(new_url)
    target["ui_api_base_url"] = normalized
    return normalized


def is_authenticated(*, state: Optional[MutableMapping[str, Any]] = None) -> bool:
    """Return True if the current server-side UI session passed backend verification."""
    target = init_session_state(state)
    return bool(target.get("ui_is_authenticated", False))


def is_supervisor_view(*, state: Optional[MutableMapping[str, Any]] = None) -> bool:
    """Return True when authenticated and currently in the Supervisor UI view."""
    target = init_session_state(state)
    return bool(
        target.get("ui_is_authenticated", False)
        and str(target.get("ui_role", "")).upper() == ROLE_SUPERVISOR
    )


def get_ticket_draft(
    ticket_id: str,
    default: str = "",
    *,
    state: Optional[MutableMapping[str, Any]] = None,
) -> str:
    """Read an agent's per-ticket editable LLM draft reply."""
    target = init_session_state(state)
    drafts = target.get("ui_llm_drafts")
    if not isinstance(drafts, dict):
        drafts = {}
        target["ui_llm_drafts"] = drafts
    value = drafts.get(str(ticket_id))
    return value if isinstance(value, str) else default


def set_ticket_draft(
    ticket_id: str,
    draft_text: str,
    *,
    state: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Store an agent's editable reply draft scoped strictly to ticket_id."""
    if not str(ticket_id).strip():
        raise ValueError("ticket_id must be non-empty.")
    target = init_session_state(state)
    drafts = target.get("ui_llm_drafts")
    if not isinstance(drafts, dict):
        drafts = {}
        target["ui_llm_drafts"] = drafts
    drafts[str(ticket_id)] = draft_text


def clear_ticket_draft(
    ticket_id: str,
    *,
    state: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Remove any cached reply draft for ticket_id."""
    target = init_session_state(state)
    drafts = target.get("ui_llm_drafts")
    if isinstance(drafts, dict):
        drafts.pop(str(ticket_id), None)
