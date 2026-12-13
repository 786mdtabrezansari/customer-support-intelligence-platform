"""Customer Portal validation, view-model helpers, and UI components (Phase 7 Step 7.3.1–7.3.3).

Aligned with ``TicketCreateRequest``, ``TicketDetailResponse``,
``CustomerTicketStatusRequest``, and ``CustomerTicketStatusResponse``.

Strict ADR 0006 compliance: communicates with FastAPI exclusively via
``SupportAPIClient`` and never imports ``src.database``, ``src.services``,
``src.ml``, ``src.core.config``, or ``src.schemas``.
"""

from __future__ import annotations

from datetime import datetime
import re
from typing import Any, Callable, Mapping, Optional

import streamlit as st

from src.ui.api_client import (
    APIClientError,
    APIConnectionError,
    APIForbiddenError,
    APINotFoundError,
    APIRateLimitError,
    APIServerError,
    APIValidationError,
    SupportAPIClient,
)
from src.ui.components.sidebar import get_api_client
from src.ui.components.sla_badges import (
    format_priority_badge_text,
    format_sla_badge_text,
    format_sla_countdown,
    parse_iso_datetime,
    render_sla_badge_html,
)

CHANNEL_OPTIONS: tuple[str, ...] = ("WEB", "EMAIL", "CHAT", "WHATSAPP")
PRIORITY_OPTIONS: tuple[str, ...] = ("CRITICAL", "HIGH", "MEDIUM", "LOW")

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_TICKET_NUMBER_RE = re.compile(r"^CS-\d+$")

_LAST_CREATED_KEY: str = "ui_last_created_ticket"
_SUBMIT_VERSION_KEY: str = "_customer_submit_form_version"
_SUBMIT_IN_FLIGHT_KEY: str = "_customer_submit_in_flight"
_SUBMIT_CONSUMED_VERSION_KEY: str = "_customer_submit_consumed_version"

_LAST_STATUS_KEY: str = "ui_last_customer_status"
_STATUS_IN_FLIGHT_KEY: str = "_customer_status_in_flight"
_STATUS_VERSION_KEY: str = "_customer_status_form_version"


def _clean_text_field(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _validate_email(email: Any, *, field_label: str = "Customer email") -> tuple[str, Optional[str]]:
    cleaned = _clean_text_field(email).lower()
    if not cleaned:
        return "", f"{field_label} is required."
    if len(cleaned) < 3 or len(cleaned) > 255 or not _EMAIL_RE.match(cleaned):
        return cleaned, f"{field_label} must be a valid email address (3–255 characters)."
    return cleaned, None


def _format_utc_display(value: Any, *, empty_label: str = "Pending") -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return empty_label
    try:
        dt = parse_iso_datetime(value)
    except (TypeError, ValueError):
        return str(value)
    if dt is None:
        return empty_label
    return dt.strftime("%Y-%m-%d %H:%M UTC")


def validate_ticket_submission_inputs(
    *,
    customer_name: Any,
    customer_email: Any,
    subject: Any,
    description: Any,
    channel: Any = "WEB",
    customer_phone: Any = None,
    priority_override: Any = None,
    allow_priority_override: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Validate and normalize public/staff ticket intake inputs locally.

    ``priority_override`` is rejected unless ``allow_priority_override=True``
    (reserved for the authenticated Supervisor UI view). Server-side FastAPI
    validation and RBAC remain authoritative. Returns ``(normalized_payload, errors)``.
    """
    errors: list[str] = []

    clean_name = _clean_text_field(customer_name)
    if not clean_name:
        errors.append("Customer name is required.")
    elif len(clean_name) > 150:
        errors.append("Customer name must be 150 characters or fewer.")

    clean_email, email_err = _validate_email(customer_email)
    if email_err:
        errors.append(email_err)

    clean_phone: Optional[str] = None
    if customer_phone is not None:
        if not isinstance(customer_phone, str):
            errors.append("Customer phone must be text if provided.")
        else:
            stripped_phone = customer_phone.strip()
            if stripped_phone:
                if len(stripped_phone) > 30:
                    errors.append("Customer phone must be 30 characters or fewer.")
                else:
                    clean_phone = stripped_phone

    clean_subject = _clean_text_field(subject)
    if not clean_subject:
        errors.append("Subject is required.")
    elif len(clean_subject) > 255:
        errors.append("Subject must be 255 characters or fewer.")

    clean_description = _clean_text_field(description)
    if not clean_description:
        errors.append("Description is required.")
    elif len(clean_description) > 10000:
        errors.append("Description must be 10000 characters or fewer.")

    if clean_subject and clean_description:
        combined = f"{clean_subject} {clean_description}"
        if not any(ch.isalnum() for ch in combined):
            errors.append(
                "Ticket subject and description must contain valid alphanumeric content."
            )

    clean_channel = _clean_text_field(channel).upper() if channel is not None else "WEB"
    if clean_channel not in CHANNEL_OPTIONS:
        errors.append(
            f"Channel must be one of: {', '.join(CHANNEL_OPTIONS)}."
        )

    clean_priority_override: Optional[str] = None
    if priority_override is not None:
        if not isinstance(priority_override, str):
            errors.append(
                "Priority override is restricted to authenticated Supervisors."
                if not allow_priority_override
                else f"Priority override must be one of: {', '.join(PRIORITY_OPTIONS)}."
            )
        else:
            stripped_prio = priority_override.strip().upper()
            if stripped_prio:
                if not allow_priority_override:
                    errors.append(
                        "Priority override is restricted to authenticated Supervisors."
                    )
                elif stripped_prio not in PRIORITY_OPTIONS:
                    errors.append(
                        f"Priority override must be one of: {', '.join(PRIORITY_OPTIONS)}."
                    )
                else:
                    clean_priority_override = stripped_prio

    payload: dict[str, Any] = {
        "customer_name": clean_name,
        "customer_email": clean_email,
        "customer_phone": clean_phone,
        "subject": clean_subject,
        "description": clean_description,
        "channel": clean_channel,
        "priority_override": clean_priority_override,
    }
    return payload, errors


def validate_status_lookup_inputs(
    *,
    ticket_number: Any,
    customer_email: Any,
) -> tuple[dict[str, str], list[str]]:
    """Validate and normalize customer ticket status lookup credentials.

    Enforces ``^CS-\\d+$`` uppercase normalization and email validation matching
    ``CustomerTicketStatusRequest`` before submitting to the rate-limited endpoint.
    """
    errors: list[str] = []

    clean_ticket_number = _clean_text_field(ticket_number).upper()
    if not clean_ticket_number:
        errors.append("Ticket number is required (e.g., CS-10001).")
    elif (
        len(clean_ticket_number) < 4
        or len(clean_ticket_number) > 30
        or not _TICKET_NUMBER_RE.match(clean_ticket_number)
    ):
        errors.append("Ticket number must follow CS-XXXXX format (e.g., CS-10001).")

    clean_email, email_err = _validate_email(customer_email)
    if email_err:
        errors.append(email_err)

    payload = {
        "ticket_number": clean_ticket_number,
        "customer_email": clean_email,
    }
    return payload, errors


def format_submission_confirmation(
    ticket_response: Mapping[str, Any],
    *,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Format strictly customer-safe fields from POST /api/v1/tickets response.

    Excludes internal ML confidence/predictions, human-review flags, assignment
    details, audit events, internal messages, LLM drafts, and customer PII.
    """
    if not isinstance(ticket_response, Mapping):
        raise ValueError("ticket_response must be a mapping.")
    ticket_number = _clean_text_field(ticket_response.get("ticket_number")).upper()
    if not ticket_number:
        raise ValueError("ticket_response must include ticket_number.")

    status = _clean_text_field(ticket_response.get("status")).upper() or "OPEN"
    priority = _clean_text_field(ticket_response.get("priority")).upper() or "UNKNOWN"
    department = _clean_text_field(ticket_response.get("department")).upper() or "UNKNOWN"
    sla_status = _clean_text_field(ticket_response.get("sla_status")).upper() or "ON_TRACK"
    channel = _clean_text_field(ticket_response.get("channel")).upper() or "WEB"
    subject = _clean_text_field(ticket_response.get("subject"))

    response_deadline = ticket_response.get("sla_response_deadline")
    resolution_deadline = ticket_response.get("sla_resolution_deadline")
    created_at = ticket_response.get("created_at")
    resolved_at = ticket_response.get("resolved_at")

    return {
        "ticket_number": ticket_number,
        "subject": subject,
        "channel": channel,
        "status": status,
        "priority": priority,
        "priority_badge_text": format_priority_badge_text(priority),
        "department": department,
        "sla_status": sla_status,
        "sla_countdown": format_sla_countdown(
            resolution_deadline,
            sla_status=sla_status,
            status=status,
            resolved_at=resolved_at,
            now=now,
        ),
        "sla_badge_text": format_sla_badge_text(
            sla_status,
            resolution_deadline,
            status=status,
            resolved_at=resolved_at,
            now=now,
        ),
        "sla_response_deadline": response_deadline,
        "sla_response_deadline_display": _format_utc_display(
            response_deadline, empty_label="N/A"
        ),
        "sla_resolution_deadline": resolution_deadline,
        "sla_resolution_deadline_display": _format_utc_display(
            resolution_deadline, empty_label="N/A"
        ),
        "created_at": created_at,
        "created_at_display": _format_utc_display(created_at, empty_label="N/A"),
    }


def format_status_lookup_summary(
    status_response: Mapping[str, Any],
    *,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Format strictly fields supported by CustomerTicketStatusResponse."""
    if not isinstance(status_response, Mapping):
        raise ValueError("status_response must be a mapping.")
    ticket_number = _clean_text_field(status_response.get("ticket_number")).upper()
    if not ticket_number:
        raise ValueError("status_response must include ticket_number.")

    status = _clean_text_field(status_response.get("status")).upper() or "UNKNOWN"
    priority = _clean_text_field(status_response.get("priority")).upper() or "UNKNOWN"
    department = _clean_text_field(status_response.get("department")).upper() or "UNKNOWN"
    sla_status = _clean_text_field(status_response.get("sla_status")).upper() or "UNKNOWN"
    channel = _clean_text_field(status_response.get("channel")).upper() or "UNKNOWN"
    subject = _clean_text_field(status_response.get("subject"))

    response_deadline = status_response.get("sla_response_deadline")
    resolution_deadline = status_response.get("sla_resolution_deadline")
    first_responded_at = status_response.get("first_responded_at")
    resolved_at = status_response.get("resolved_at")

    return {
        "ticket_number": ticket_number,
        "subject": subject,
        "channel": channel,
        "status": status,
        "priority": priority,
        "priority_badge_text": format_priority_badge_text(priority),
        "department": department,
        "sla_status": sla_status,
        "sla_countdown": format_sla_countdown(
            resolution_deadline,
            sla_status=sla_status,
            status=status,
            resolved_at=resolved_at,
            now=now,
        ),
        "sla_badge_text": format_sla_badge_text(
            sla_status,
            resolution_deadline,
            status=status,
            resolved_at=resolved_at,
            now=now,
        ),
        "sla_response_deadline": response_deadline,
        "sla_response_deadline_display": _format_utc_display(
            response_deadline, empty_label="N/A"
        ),
        "sla_resolution_deadline": resolution_deadline,
        "sla_resolution_deadline_display": _format_utc_display(
            resolution_deadline, empty_label="N/A"
        ),
        "first_responded_at": first_responded_at,
        "first_responded_at_display": _format_utc_display(
            first_responded_at, empty_label="Pending"
        ),
        "resolved_at": resolved_at,
        "resolved_at_display": _format_utc_display(resolved_at, empty_label="Pending"),
    }


def _format_submission_error(exc: APIClientError) -> str:
    """Map REST submission failures into clear customer-friendly error messages."""
    if isinstance(exc, APIValidationError):
        return f"Please check your ticket details: {exc.message}"
    if isinstance(exc, APIForbiddenError):
        return f"Submission denied: {exc.message}"
    if isinstance(exc, APIRateLimitError):
        retry_note = f" Please wait {int(exc.retry_after)}s." if exc.retry_after else ""
        return f"Too many requests submitted.{retry_note}"
    if isinstance(exc, APIConnectionError):
        return f"Unable to reach the support API ({exc.message}). Please try again."
    if isinstance(exc, APIServerError):
        return f"Server error ({exc.status_code}): Unable to create ticket right now."
    return exc.message


def _render_submission_confirmation(confirmation: Mapping[str, Any]) -> None:
    """Render allow-listed customer-safe confirmation metrics and SLA deadlines."""
    st.success(
        f"Ticket submitted! Your tracking number is **{confirmation['ticket_number']}**."
    )
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tracking ID", confirmation["ticket_number"])
        c2.metric("Status", confirmation["status"])
        c3.metric("Department", confirmation["department"])
        c4.metric("Priority", confirmation["priority_badge_text"])

        st.markdown(f"**Subject:** {confirmation['subject']} · **Channel:** {confirmation['channel']}")
        st.markdown(
            render_sla_badge_html(
                confirmation["sla_status"],
                confirmation["sla_resolution_deadline"],
                status=confirmation["status"],
            ),
            unsafe_allow_html=True,
        )
        d1, d2, d3 = st.columns(3)
        d1.caption(f"First Response SLA: **{confirmation['sla_response_deadline_display']}**")
        d2.caption(f"Resolution SLA: **{confirmation['sla_resolution_deadline_display']}**")
        d3.caption(f"Submitted: **{confirmation['created_at_display']}**")

        st.info(
            "Please save your **Tracking ID** (`"
            f"{confirmation['ticket_number']}"
            "`) and email address to check status later."
        )


def render_submit_ticket_view(
    *,
    client_factory: Optional[Callable[[], SupportAPIClient]] = None,
) -> Optional[dict[str, Any]]:
    """Render the public customer-facing Submit Ticket form (Step 7.3.2).

    Works without staff authentication, omits ``priority_override``, validates
    inputs with ``validate_ticket_submission_inputs()``, guards against duplicate
    in-flight submissions, resets inputs on success, and renders customer-safe
    confirmation via ``format_submission_confirmation()``.
    """
    st.subheader("Submit a Support Ticket")
    st.caption(
        "Tell us about your issue and our platform will route your request and "
        "assign an SLA target automatically."
    )

    st.session_state.setdefault(_LAST_CREATED_KEY, None)
    st.session_state.setdefault(_SUBMIT_VERSION_KEY, 0)
    st.session_state.setdefault(_SUBMIT_IN_FLIGHT_KEY, False)
    st.session_state.setdefault(_SUBMIT_CONSUMED_VERSION_KEY, -1)

    form_version = int(st.session_state[_SUBMIT_VERSION_KEY])
    in_flight = bool(st.session_state[_SUBMIT_IN_FLIGHT_KEY])
    key_prefix = f"customer_submit_v{form_version}"

    if in_flight:
        st.warning("A ticket submission is already in progress. Please wait.")

    with st.form(key=f"customer_submit_ticket_form_{form_version}", clear_on_submit=False):
        col_left, col_right = st.columns(2)
        with col_left:
            customer_name = st.text_input(
                "Customer Name *",
                key=f"{key_prefix}_name",
                max_chars=150,
                placeholder="e.g. Rahul Kumar",
            )
            customer_email = st.text_input(
                "Customer Email *",
                key=f"{key_prefix}_email",
                max_chars=255,
                placeholder="e.g. rahul@example.com",
            )
        with col_right:
            customer_phone = st.text_input(
                "Phone (optional)",
                key=f"{key_prefix}_phone",
                max_chars=30,
                placeholder="e.g. +91-9876543210",
            )
            channel = st.selectbox(
                "Channel",
                options=list(CHANNEL_OPTIONS),
                index=0,
                key=f"{key_prefix}_channel",
            )

        subject = st.text_input(
            "Subject *",
            key=f"{key_prefix}_subject",
            max_chars=255,
            placeholder="Brief summary of your issue",
        )
        description = st.text_area(
            "Description *",
            key=f"{key_prefix}_description",
            max_chars=10000,
            height=150,
            placeholder="Describe what happened, including any order or transaction ID...",
        )

        submitted = st.form_submit_button(
            "Submit Ticket",
            type="primary",
            use_container_width=True,
            disabled=in_flight,
        )

    if submitted:
        if (
            bool(st.session_state.get(_SUBMIT_IN_FLIGHT_KEY, False))
            or st.session_state.get(_SUBMIT_CONSUMED_VERSION_KEY) == form_version
        ):
            st.warning(
                "Duplicate submission prevented. Please review your confirmation below "
                "or submit a new request."
            )
        else:
            st.session_state[_LAST_CREATED_KEY] = None
            payload, errors = validate_ticket_submission_inputs(
                customer_name=customer_name,
                customer_email=customer_email,
                subject=subject,
                description=description,
                channel=channel,
                customer_phone=customer_phone,
                priority_override=None,
                allow_priority_override=False,
            )
            if errors:
                for err in errors:
                    st.error(err)
            else:
                factory = client_factory or get_api_client
                st.session_state[_SUBMIT_IN_FLIGHT_KEY] = True
                try:
                    with st.spinner("Submitting your support ticket..."):
                        with factory() as client:
                            created_ticket = client.create_ticket(
                                customer_name=payload["customer_name"],
                                customer_email=payload["customer_email"],
                                subject=payload["subject"],
                                description=payload["description"],
                                channel=payload["channel"],
                                customer_phone=payload["customer_phone"],
                                priority_override=None,
                                api_key=None,
                            )
                except APIClientError as exc:
                    st.error(_format_submission_error(exc))
                else:
                    confirmation = format_submission_confirmation(created_ticket)
                    st.session_state[_LAST_CREATED_KEY] = confirmation
                    st.session_state[_SUBMIT_CONSUMED_VERSION_KEY] = form_version
                    st.session_state[_SUBMIT_VERSION_KEY] = form_version + 1
                    st.session_state[_SUBMIT_IN_FLIGHT_KEY] = False
                    for suffix in ("_name", "_email", "_phone", "_channel", "_subject", "_description"):
                        st.session_state.pop(f"{key_prefix}{suffix}", None)
                    st.rerun()
                finally:
                    st.session_state[_SUBMIT_IN_FLIGHT_KEY] = False

    last_created = st.session_state.get(_LAST_CREATED_KEY)
    if isinstance(last_created, Mapping):
        _render_submission_confirmation(last_created)
        return dict(last_created)
    return None


def _format_status_lookup_error(exc: APIClientError) -> tuple[str, str]:
    """Map ticket status lookup errors without revealing ticket/email existence."""
    if isinstance(exc, APINotFoundError):
        return (
            "warning",
            "No matching ticket was found for that tracking number and email address. "
            "Please verify both fields and try again.",
        )
    if isinstance(exc, APIRateLimitError):
        if exc.retry_after is not None:
            wait_seconds = max(1, int(exc.retry_after))
            return (
                "warning",
                f"Too many status lookup attempts (429). Please wait {wait_seconds}s and try again.",
            )
        return (
            "warning",
            "Too many status lookup attempts (429). Please wait a moment and try again.",
        )
    if isinstance(exc, APIValidationError):
        return ("error", f"Please check your lookup details: {exc.message}")
    if isinstance(exc, APIConnectionError):
        return ("error", f"Unable to reach the support API ({exc.message}). Please try again.")
    if isinstance(exc, APIServerError):
        return (
            "error",
            f"Server error ({exc.status_code}): Unable to look up ticket status right now.",
        )
    return ("error", exc.message)


def _render_status_lookup_card(summary: Mapping[str, Any]) -> None:
    """Render sanitized CustomerTicketStatusResponse fields and SLA countdowns."""
    with st.container(border=True):
        st.markdown(
            f"**{summary['ticket_number']}** — {summary['subject']} "
            f"· **Channel:** {summary['channel']}"
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Ticket Number", summary["ticket_number"])
        c2.metric("Status", summary["status"])
        c3.metric("Department", summary["department"])
        c4.metric("Priority", summary["priority_badge_text"])

        st.markdown(
            render_sla_badge_html(
                summary["sla_status"],
                summary["sla_resolution_deadline"],
                status=summary["status"],
                resolved_at=summary["resolved_at"],
            ),
            unsafe_allow_html=True,
        )

        m1, m2 = st.columns(2)
        m1.caption(f"Response SLA Deadline: **{summary['sla_response_deadline_display']}**")
        m1.caption(f"First Response Logged: **{summary['first_responded_at_display']}**")
        m2.caption(f"Resolution SLA Deadline: **{summary['sla_resolution_deadline_display']}**")
        m2.caption(f"Resolved At: **{summary['resolved_at_display']}**")


def render_track_ticket_status_view(
    *,
    client_factory: Optional[Callable[[], SupportAPIClient]] = None,
) -> Optional[dict[str, Any]]:
    """Render the public Track Ticket Status lookup view (Step 7.3.3).

    Works without staff authentication, validates inputs via
    ``validate_status_lookup_inputs()``, queries FastAPI exclusively through
    ``SupportAPIClient.lookup_customer_ticket_status()``, preserves inputs on
    failure, protects against concurrent duplicate requests, and displays only
    sanitized fields from ``format_status_lookup_summary()``.
    """
    st.subheader("Track Ticket Status")
    st.caption(
        "Enter your tracking number (e.g. CS-10001) and the email address used "
        "when submitting the ticket to view sanitized SLA and status updates."
    )

    st.session_state.setdefault(_LAST_STATUS_KEY, None)
    st.session_state.setdefault(_STATUS_IN_FLIGHT_KEY, False)
    st.session_state.setdefault(_STATUS_VERSION_KEY, 0)

    status_version = int(st.session_state[_STATUS_VERSION_KEY])
    in_flight = bool(st.session_state[_STATUS_IN_FLIGHT_KEY])
    key_prefix = f"customer_status_v{status_version}"

    if in_flight:
        st.warning("A ticket status lookup is already in progress. Please wait.")

    with st.form(key=f"customer_track_status_form_{status_version}", clear_on_submit=False):
        col_ticket, col_email = st.columns(2)
        with col_ticket:
            ticket_number = st.text_input(
                "Ticket Number *",
                key=f"{key_prefix}_ticket_number",
                max_chars=30,
                placeholder="e.g. CS-10001",
            )
        with col_email:
            customer_email = st.text_input(
                "Customer Email *",
                key=f"{key_prefix}_email",
                max_chars=255,
                placeholder="e.g. rahul@example.com",
            )

        submitted = st.form_submit_button(
            "Check Ticket Status",
            type="primary",
            use_container_width=True,
            disabled=in_flight,
        )

    if submitted:
        if bool(st.session_state.get(_STATUS_IN_FLIGHT_KEY, False)):
            st.warning("A ticket status lookup is already in progress. Please wait.")
        else:
            payload, errors = validate_status_lookup_inputs(
                ticket_number=ticket_number,
                customer_email=customer_email,
            )
            if errors:
                st.session_state[_LAST_STATUS_KEY] = None
                for err in errors:
                    st.error(err)
            else:
                factory = client_factory or get_api_client
                st.session_state[_STATUS_IN_FLIGHT_KEY] = True
                try:
                    with st.spinner("Checking ticket status..."):
                        with factory() as client:
                            raw_status = client.lookup_customer_ticket_status(
                                ticket_number=payload["ticket_number"],
                                customer_email=payload["customer_email"],
                            )
                except APIClientError as exc:
                    st.session_state[_LAST_STATUS_KEY] = None
                    severity, message = _format_status_lookup_error(exc)
                    if severity == "warning":
                        st.warning(message)
                    else:
                        st.error(message)
                else:
                    summary = format_status_lookup_summary(raw_status)
                    st.session_state[_LAST_STATUS_KEY] = summary
                finally:
                    st.session_state[_STATUS_IN_FLIGHT_KEY] = False

    last_status = st.session_state.get(_LAST_STATUS_KEY)
    if isinstance(last_status, Mapping):
        _render_status_lookup_card(last_status)
        if st.button("Clear Status Result", key=f"{key_prefix}_clear_btn"):
            st.session_state[_LAST_STATUS_KEY] = None
            st.session_state[_STATUS_VERSION_KEY] = status_version + 1
            for suffix in ("_ticket_number", "_email"):
                st.session_state.pop(f"{key_prefix}{suffix}", None)
            st.rerun()
        return dict(last_status)
    return None

