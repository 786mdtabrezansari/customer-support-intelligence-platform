"""Pure Python Agent Workbench logic, contract validators & SLA helpers (Step 7.4.1).

Strictly decoupled from Streamlit, ``src.ui.state``, ``src.database``,
``src.services``, ``src.ml``, ``src.core.config``, and ``src.schemas`` (ADR 0006).
"""

from __future__ import annotations

from datetime import datetime, timezone
import html
from typing import Any, Mapping, Optional, Sequence

from src.ui.components.sla_badges import (
    format_human_review_badge,
    format_priority_badge_text,
    format_sla_badge_text,
    format_sla_countdown,
    parse_iso_datetime,
)

WORKBENCH_STATUS_OPTIONS: tuple[str, ...] = (
    "OPEN",
    "ASSIGNED",
    "IN_PROGRESS",
    "ESCALATED",
    "RESOLVED",
    "CLOSED",
)
WORKBENCH_ACTIVE_STATES: frozenset[str] = frozenset(
    {"OPEN", "ASSIGNED", "IN_PROGRESS", "ESCALATED"}
)
WORKBENCH_PRIORITY_OPTIONS: tuple[str, ...] = ("CRITICAL", "HIGH", "MEDIUM", "LOW")
WORKBENCH_DEPARTMENT_OPTIONS: tuple[str, ...] = (
    "PAYMENTS",
    "LOGISTICS",
    "ACCOUNTS",
    "TECHNICAL",
)
WORKBENCH_SLA_STATUS_OPTIONS: tuple[str, ...] = (
    "ON_TRACK",
    "APPROACHING_DEADLINE",
    "BREACHED",
)

UI_DEFAULT_PAGE_LIMIT: int = 25
MAX_PAGE_LIMIT: int = 200

_SLA_URGENCY_RANK: dict[str, int] = {
    "BREACHED": 0,
    "APPROACHING_DEADLINE": 1,
    "ON_TRACK": 2,
}
_PRIORITY_URGENCY_RANK: dict[str, int] = {
    "CRITICAL": 0,
    "HIGH": 1,
    "MEDIUM": 2,
    "LOW": 3,
}


def _clean_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        return str(value).strip() or None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _normalize_enum_filter(
    value: Any,
    allowed: tuple[str, ...],
    label: str,
) -> tuple[Optional[str], Optional[str]]:
    if value is None:
        return None, None
    if not isinstance(value, str):
        return None, f"{label} must be one of: {', '.join(allowed)}."
    cleaned = value.strip().upper()
    if not cleaned:
        return None, None
    if cleaned not in allowed:
        return None, f"{label} must be one of: {', '.join(allowed)}."
    return cleaned, None


def _validate_optional_bounded_text(
    value: Any,
    *,
    label: str,
    max_length: int,
) -> tuple[Optional[str], Optional[str]]:
    if value is None:
        return None, None
    if not isinstance(value, str):
        return None, f"{label} must be text."
    cleaned = value.strip()
    if not cleaned:
        return None, None
    if len(cleaned) > max_length:
        return None, f"{label} must be {max_length} characters or fewer."
    return cleaned, None


def _validate_required_bounded_text(
    value: Any,
    *,
    label: str,
    max_length: int,
) -> tuple[str, Optional[str]]:
    if not isinstance(value, str):
        return "", f"{label} is required."
    cleaned = value.strip()
    if not cleaned:
        return "", f"{label} is required."
    if len(cleaned) > max_length:
        return cleaned, f"{label} must be {max_length} characters or fewer."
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


def escape_display_text(value: Any, *, fallback: str = "") -> str:
    """HTML-escape untrusted strings before inserting into HTML snippets."""
    if value is None:
        return fallback
    return html.escape(str(value), quote=True)


def build_ticket_filter_params(
    *,
    status: Any = None,
    priority: Any = None,
    department: Any = None,
    sla_status: Any = None,
    requires_human_review: Any = None,
    customer_id: Any = None,
    assigned_to: Any = None,
    search: Any = None,
    limit: Any = UI_DEFAULT_PAGE_LIMIT,
    offset: Any = 0,
    use_server_sla_filter: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Validate and normalize workbench filter/pagination inputs against TicketFilterParams.

    Note: By default ``use_server_sla_filter=False`` omits ``sla_status`` from
    ``api_params`` and passes it via ``live_sla_filter`` instead, because backend
    ``TicketRepository.list_tickets`` filters on persisted DB ``Ticket.sla_status``
    whereas ``TicketService.list_tickets`` returns dynamically recalculated live SLA.
    """
    errors: list[str] = []

    norm_status, err = _normalize_enum_filter(status, WORKBENCH_STATUS_OPTIONS, "Status")
    if err:
        errors.append(err)

    norm_priority, err = _normalize_enum_filter(
        priority, WORKBENCH_PRIORITY_OPTIONS, "Priority"
    )
    if err:
        errors.append(err)

    norm_department, err = _normalize_enum_filter(
        department, WORKBENCH_DEPARTMENT_OPTIONS, "Department"
    )
    if err:
        errors.append(err)

    norm_sla, err = _normalize_enum_filter(
        sla_status, WORKBENCH_SLA_STATUS_OPTIONS, "SLA status"
    )
    if err:
        errors.append(err)

    norm_review: Optional[bool] = None
    if requires_human_review is not None:
        if not isinstance(requires_human_review, bool):
            errors.append("Requires human review filter must be True, False, or None.")
        else:
            norm_review = requires_human_review

    norm_customer_id: Optional[int] = None
    if customer_id is not None:
        if isinstance(customer_id, bool):
            errors.append("Customer ID must be a positive integer (>= 1).")
        elif isinstance(customer_id, int):
            if customer_id < 1:
                errors.append("Customer ID must be a positive integer (>= 1).")
            else:
                norm_customer_id = customer_id
        elif isinstance(customer_id, str):
            stripped_cid = customer_id.strip()
            if stripped_cid:
                if stripped_cid.isascii() and stripped_cid.isdigit():
                    parsed_cid = int(stripped_cid)
                    if parsed_cid < 1:
                        errors.append("Customer ID must be a positive integer (>= 1).")
                    else:
                        norm_customer_id = parsed_cid
                else:
                    errors.append("Customer ID must be a positive integer (>= 1).")
        else:
            errors.append("Customer ID must be a positive integer (>= 1).")

    norm_assigned, err = _validate_optional_bounded_text(
        assigned_to, label="Assigned agent", max_length=120
    )
    if err:
        errors.append(err)

    norm_search, err = _validate_optional_bounded_text(
        search, label="Search query", max_length=120
    )
    if err:
        errors.append(err)

    norm_limit: int = UI_DEFAULT_PAGE_LIMIT
    if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= MAX_PAGE_LIMIT):
        errors.append(f"Page limit must be an integer between 1 and {MAX_PAGE_LIMIT}.")
    else:
        norm_limit = limit

    norm_offset: int = 0
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        errors.append("Pagination offset must be a non-negative integer (>= 0).")
    else:
        norm_offset = offset

    api_params: dict[str, Any] = {
        "limit": norm_limit,
        "offset": norm_offset,
    }
    if norm_status is not None:
        api_params["status"] = norm_status
    if norm_priority is not None:
        api_params["priority"] = norm_priority
    if norm_department is not None:
        api_params["department"] = norm_department
    if use_server_sla_filter and norm_sla is not None:
        api_params["sla_status"] = norm_sla
    if norm_review is not None:
        api_params["requires_human_review"] = norm_review
    if norm_customer_id is not None:
        api_params["customer_id"] = norm_customer_id
    if norm_assigned is not None:
        api_params["assigned_to"] = norm_assigned
    if norm_search is not None:
        api_params["search"] = norm_search

    return {"api_params": api_params, "live_sla_filter": norm_sla}, errors


def validate_assign_inputs(
    *,
    agent_name: Any,
    notes: Any = None,
    allow_supervisor: bool = True,
) -> tuple[dict[str, Any], list[str]]:
    """Validate TicketAssignRequest inputs (`agent_name` 1..120, `notes` <= 1000).

    Includes an optional Supervisor UI guard (default ``allow_supervisor=True`` for
    backward compatibility with direct contract validators; Supervisor UI flows pass
    ``allow_supervisor=is_supervisor_view()`` while backend RBAC remains authoritative).
    """
    errors: list[str] = []
    if not allow_supervisor:
        errors.append("Assigning tickets is restricted to authenticated Supervisors.")
    clean_agent, err = _validate_required_bounded_text(
        agent_name, label="Agent name", max_length=120
    )
    if err:
        errors.append(err)
    clean_notes, err = _validate_optional_bounded_text(
        notes, label="Assignment notes", max_length=1000
    )
    if err:
        errors.append(err)
    return {"agent_name": clean_agent, "notes": clean_notes}, errors


def validate_reply_inputs(*, message_body: Any) -> tuple[dict[str, str], list[str]]:
    """Validate TicketReplyRequest input (`message_body` 1..10000; author server-derived)."""
    clean_body, err = _validate_required_bounded_text(
        message_body, label="Reply message", max_length=10000
    )
    errors = [err] if err else []
    return {"message_body": clean_body}, errors


def validate_priority_override_inputs(
    *,
    new_priority: Any,
    reason: Any = None,
    allow_supervisor: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Validate TicketPriorityOverrideRequest inputs with Supervisor UI guard."""
    errors: list[str] = []
    if not allow_supervisor:
        errors.append("Priority override is restricted to authenticated Supervisors.")

    clean_priority: Optional[str] = None
    if not isinstance(new_priority, str) or not new_priority.strip():
        errors.append("New priority is required.")
    else:
        candidate = new_priority.strip().upper()
        if candidate not in WORKBENCH_PRIORITY_OPTIONS:
            errors.append(
                f"New priority must be one of: {', '.join(WORKBENCH_PRIORITY_OPTIONS)}."
            )
        else:
            clean_priority = candidate

    clean_reason, err = _validate_optional_bounded_text(
        reason, label="Override reason", max_length=1000
    )
    if err:
        errors.append(err)

    return {"new_priority": clean_priority, "reason": clean_reason}, errors


def validate_escalate_inputs(
    *,
    reason: Any,
    new_priority: Any = None,
    allow_priority_change: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Validate TicketEscalateRequest inputs (`reason` 1..1000, optional Supervisor priority)."""
    errors: list[str] = []
    clean_reason, err = _validate_required_bounded_text(
        reason, label="Escalation reason", max_length=1000
    )
    if err:
        errors.append(err)

    clean_priority: Optional[str] = None
    if new_priority is not None:
        if not isinstance(new_priority, str):
            errors.append(
                "Changing priority during escalation is restricted to authenticated Supervisors."
                if not allow_priority_change
                else f"New priority must be one of: {', '.join(WORKBENCH_PRIORITY_OPTIONS)}."
            )
        else:
            stripped_prio = new_priority.strip().upper()
            if stripped_prio:
                if not allow_priority_change:
                    errors.append(
                        "Changing priority during escalation is restricted to authenticated Supervisors."
                    )
                elif stripped_prio not in WORKBENCH_PRIORITY_OPTIONS:
                    errors.append(
                        f"New priority must be one of: {', '.join(WORKBENCH_PRIORITY_OPTIONS)}."
                    )
                else:
                    clean_priority = stripped_prio

    return {"reason": clean_reason, "new_priority": clean_priority}, errors


def validate_resolve_inputs(*, resolution_note: Any = None) -> tuple[dict[str, Optional[str]], list[str]]:
    """Validate TicketResolveRequest inputs (`resolution_note` <= 2000)."""
    clean_note, err = _validate_optional_bounded_text(
        resolution_note, label="Resolution note", max_length=2000
    )
    errors = [err] if err else []
    return {"resolution_note": clean_note}, errors


def validate_close_inputs(*, notes: Any = None) -> tuple[dict[str, Optional[str]], list[str]]:
    """Validate TicketCloseRequest inputs (`notes` <= 1000)."""
    clean_notes, err = _validate_optional_bounded_text(
        notes, label="Closing notes", max_length=1000
    )
    errors = [err] if err else []
    return {"notes": clean_notes}, errors


def get_ticket_action_capabilities(
    status: Optional[str],
    *,
    is_supervisor: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return exact role + state capability matrix matching FastAPI & TicketService precedence.

    FastAPI role dependencies (403) run before TicketService state-machine checks (409).
    Backend remains strictly authoritative on every request.
    """
    norm_status = (status or "").strip().upper()
    is_active = norm_status in WORKBENCH_ACTIVE_STATES
    is_resolved = norm_status == "RESOLVED"

    def _entry(
        role_allowed: bool,
        state_allowed: bool,
        note: Optional[str] = None,
    ) -> dict[str, Any]:
        allowed = role_allowed and state_allowed
        expected_error_code: Optional[int]
        if allowed:
            expected_error_code = None
        elif not role_allowed:
            expected_error_code = 403
        else:
            expected_error_code = 409
        return {
            "role_allowed": role_allowed,
            "state_allowed": state_allowed,
            "allowed": allowed,
            "expected_error_code": expected_error_code,
            "note": note,
        }

    return {
        "assign": _entry(
            is_supervisor,
            is_active,
            "Supervisor only; active states (OPEN, ASSIGNED, IN_PROGRESS, ESCALATED).",
        ),
        "reply": _entry(
            True,
            is_active,
            "Staff permitted in active states; backend sets assigned_to = actor.actor_id.",
        ),
        "priority_override": _entry(
            is_supervisor,
            is_active,
            "Supervisor only in active states; Option A guard may return 409 on frozen Response SLA conflict.",
        ),
        "escalate": _entry(
            True,
            is_active,
            "Staff permitted in active states (including re-escalation from ESCALATED).",
        ),
        "escalate_with_priority": _entry(
            is_supervisor,
            is_active,
            "Changing priority during escalation requires Supervisor role and active state.",
        ),
        "resolve": _entry(
            True,
            is_active,
            "Staff permitted in active states; locks resolved_at and Resolution SLA.",
        ),
        "close": _entry(
            True,
            is_resolved,
            "Permitted only from RESOLVED state.",
        ),
        "summarize": _entry(
            True,
            norm_status in (WORKBENCH_ACTIVE_STATES | {"RESOLVED", "CLOSED"}),
            "LLMService supports active, RESOLVED, and CLOSED tickets.",
        ),
    }


def _queue_sort_key(item: Mapping[str, Any]) -> tuple[int, int, float, int, float, int]:
    status = str(item.get("status") or "").strip().upper()
    active_rank = 0 if status in WORKBENCH_ACTIVE_STATES else 1

    sla_status = str(item.get("sla_status") or "").strip().upper()
    sla_rank = _SLA_URGENCY_RANK.get(sla_status, 3)

    rem_raw = item.get("resolution_remaining_minutes")
    rem_minutes = float(rem_raw) if isinstance(rem_raw, (int, float)) else float("inf")

    priority = str(item.get("priority") or "").strip().upper()
    prio_rank = _PRIORITY_URGENCY_RANK.get(priority, 4)

    created_ts = float("inf")
    created_raw = item.get("created_at")
    if created_raw is not None:
        try:
            dt = parse_iso_datetime(created_raw)
            if dt is not None:
                created_ts = dt.timestamp()
        except (TypeError, ValueError):
            created_ts = float("inf")

    id_raw = item.get("id")
    id_fallback = int(id_raw) if isinstance(id_raw, int) else 0
    return (active_rank, sla_rank, rem_minutes, prio_rank, created_ts, id_fallback)


def filter_and_sort_queue_items(
    items: Sequence[Mapping[str, Any]],
    *,
    live_sla_filter: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Filter and sort already-fetched queue rows (<= 200) by live SLA urgency.

    Operates strictly on the fetched window returned by GET /api/v1/tickets and
    does not represent global DB sorting/counts when total > fetched limit.
    """
    norm_sla: Optional[str] = None
    if isinstance(live_sla_filter, str) and live_sla_filter.strip():
        candidate = live_sla_filter.strip().upper()
        if candidate not in WORKBENCH_SLA_STATUS_OPTIONS:
            raise ValueError(
                f"Invalid live_sla_filter {live_sla_filter!r}; expected one of {WORKBENCH_SLA_STATUS_OPTIONS}."
            )
        norm_sla = candidate

    filtered: list[dict[str, Any]] = []
    for row in items:
        if not isinstance(row, Mapping):
            continue
        if norm_sla is not None:
            row_sla = str(row.get("sla_status") or "").strip().upper()
            if row_sla != norm_sla:
                continue
        filtered.append(dict(row))

    filtered.sort(key=_queue_sort_key)
    return filtered


def is_draft_dirty(
    current_draft: Optional[str],
    last_generated_reply: Optional[str],
) -> bool:
    """Return True if an agent has non-empty unsent edits differing from AI output."""
    curr = current_draft.strip() if isinstance(current_draft, str) else ""
    if not curr:
        return False
    prev = last_generated_reply.strip() if isinstance(last_generated_reply, str) else ""
    return curr != prev


def format_dual_sla_summary(
    ticket: Mapping[str, Any],
    *,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Format Response and Resolution SLA indicators and frozen statuses."""
    if not isinstance(ticket, Mapping):
        raise ValueError("ticket must be a mapping.")

    status = str(ticket.get("status") or "OPEN").strip().upper()
    first_responded_at = ticket.get("first_responded_at")
    resolved_at = ticket.get("resolved_at")

    resp_status = str(ticket.get("response_sla_status") or "ON_TRACK").strip().upper()
    res_status = str(ticket.get("resolution_sla_status") or "ON_TRACK").strip().upper()
    overall_status = str(ticket.get("sla_status") or res_status).strip().upper()

    resp_deadline = ticket.get("sla_response_deadline")
    res_deadline = ticket.get("sla_resolution_deadline")

    resp_frozen = bool(ticket.get("response_sla_frozen", first_responded_at is not None))
    res_frozen = bool(
        ticket.get(
            "resolution_sla_frozen",
            resolved_at is not None or status in {"RESOLVED", "CLOSED"},
        )
    )

    resp_countdown = format_sla_countdown(
        resp_deadline,
        sla_status=resp_status,
        status=status if first_responded_at is None else "RESOLVED",
        resolved_at=first_responded_at,
        now=now,
    )
    res_countdown = format_sla_countdown(
        res_deadline,
        sla_status=res_status,
        status=status,
        resolved_at=resolved_at,
        now=now,
    )

    return {
        "overall_sla_status": overall_status,
        "overall_sla_badge_text": format_sla_badge_text(
            overall_status,
            res_deadline,
            status=status,
            resolved_at=resolved_at,
            now=now,
        ),
        "response": {
            "status": resp_status,
            "breached": bool(ticket.get("response_sla_breached", resp_status == "BREACHED")),
            "frozen": resp_frozen,
            "remaining_minutes": ticket.get("response_remaining_minutes"),
            "elapsed_ratio": ticket.get("response_elapsed_ratio"),
            "deadline_display": _format_utc_display(resp_deadline, empty_label="N/A"),
            "responded_at_display": _format_utc_display(first_responded_at, empty_label="Pending"),
            "countdown": resp_countdown,
            "badge_text": format_sla_badge_text(
                resp_status,
                resp_deadline,
                status=status if first_responded_at is None else "RESOLVED",
                resolved_at=first_responded_at,
                now=now,
            ),
        },
        "resolution": {
            "status": res_status,
            "breached": bool(ticket.get("resolution_sla_breached", res_status == "BREACHED")),
            "frozen": res_frozen,
            "remaining_minutes": ticket.get("resolution_remaining_minutes"),
            "elapsed_ratio": ticket.get("resolution_elapsed_ratio"),
            "deadline_display": _format_utc_display(res_deadline, empty_label="N/A"),
            "resolved_at_display": _format_utc_display(resolved_at, empty_label="Pending"),
            "countdown": res_countdown,
            "badge_text": format_sla_badge_text(
                res_status,
                res_deadline,
                status=status,
                resolved_at=resolved_at,
                now=now,
            ),
        },
    }


def format_timeline_entries(ticket: Mapping[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Format conversation messages and ADR 0007 audit events safely for staff display."""
    if not isinstance(ticket, Mapping):
        raise ValueError("ticket must be a mapping.")

    raw_messages = ticket.get("messages")
    messages_out: list[dict[str, str]] = []
    if isinstance(raw_messages, list):
        for msg in raw_messages:
            if not isinstance(msg, Mapping):
                continue
            sender = str(msg.get("sender_type") or "UNKNOWN").strip().upper()
            messages_out.append(
                {
                    "sender_type": sender,
                    "message_body": str(msg.get("message_body") or ""),
                    "message_body_html": escape_display_text(msg.get("message_body") or ""),
                    "created_at_display": _format_utc_display(
                        msg.get("created_at"), empty_label="N/A"
                    ),
                }
            )

    raw_events = ticket.get("events")
    events_out: list[dict[str, str]] = []
    if isinstance(raw_events, list):
        for ev in raw_events:
            if not isinstance(ev, Mapping):
                continue
            events_out.append(
                {
                    "event_type": str(ev.get("event_type") or "UNKNOWN").strip().upper(),
                    "old_value": _clean_optional_str(ev.get("old_value")) or "—",
                    "new_value": _clean_optional_str(ev.get("new_value")) or "—",
                    "triggered_by": _clean_optional_str(ev.get("triggered_by")) or "SYSTEM",
                    "notes": str(ev.get("notes") or ""),
                    "notes_html": escape_display_text(ev.get("notes") or ""),
                    "created_at_display": _format_utc_display(
                        ev.get("created_at"), empty_label="N/A"
                    ),
                }
            )

    return {"messages": messages_out, "events": events_out}


def format_ticket_detail_summary(
    ticket: Mapping[str, Any],
    *,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Format full staff-authorized TicketDetailResponse fields (zero sentiment)."""
    if not isinstance(ticket, Mapping):
        raise ValueError("ticket must be a mapping.")
    ticket_number = _clean_optional_str(ticket.get("ticket_number"))
    if not ticket_number:
        raise ValueError("ticket must include ticket_number.")

    customer_raw = ticket.get("customer")
    customer_map = customer_raw if isinstance(customer_raw, Mapping) else {}

    priority = str(ticket.get("priority") or "UNKNOWN").strip().upper()
    predicted_priority = str(ticket.get("predicted_priority") or "UNKNOWN").strip().upper()
    cat_conf = float(ticket.get("category_confidence") or 0.0)
    prio_conf = float(ticket.get("priority_confidence") or 0.0)
    requires_review = bool(ticket.get("requires_human_review", False))

    return {
        "ticket_number": ticket_number.upper(),
        "subject": str(ticket.get("subject") or ""),
        "subject_html": escape_display_text(ticket.get("subject") or ""),
        "description": str(ticket.get("description") or ""),
        "description_html": escape_display_text(ticket.get("description") or ""),
        "channel": str(ticket.get("channel") or "WEB").strip().upper(),
        "status": str(ticket.get("status") or "OPEN").strip().upper(),
        "priority": priority,
        "priority_badge_text": format_priority_badge_text(priority),
        "priority_override": _clean_optional_str(ticket.get("priority_override")),
        "department": str(ticket.get("department") or "UNKNOWN").strip().upper(),
        "assigned_to": _clean_optional_str(ticket.get("assigned_to")) or "Unassigned",
        "customer": {
            "name": str(customer_map.get("name") or "Unknown Customer"),
            "name_html": escape_display_text(customer_map.get("name") or "Unknown Customer"),
            "email": str(customer_map.get("email") or ""),
            "phone": _clean_optional_str(customer_map.get("phone")) or "—",
        },
        "ml": {
            "predicted_category": str(ticket.get("predicted_category") or "UNKNOWN").strip().upper(),
            "category_confidence": cat_conf,
            "category_confidence_pct": f"{round(cat_conf * 100)}%",
            "predicted_priority": predicted_priority,
            "priority_confidence": prio_conf,
            "priority_confidence_pct": f"{round(prio_conf * 100)}%",
            "requires_human_review": requires_review,
            "review_badge_text": format_human_review_badge(
                requires_review, min(cat_conf, prio_conf)
            ),
            "inference_latency_ms": ticket.get("inference_latency_ms"),
        },
        "dual_sla": format_dual_sla_summary(ticket, now=now),
        "llm_summary": _clean_optional_str(ticket.get("llm_summary")),
        "suggested_response": _clean_optional_str(ticket.get("suggested_response")),
        "timeline": format_timeline_entries(ticket),
        "created_at_display": _format_utc_display(ticket.get("created_at"), empty_label="N/A"),
        "updated_at_display": _format_utc_display(ticket.get("updated_at"), empty_label="N/A"),
    }


_LLM_SOURCE_LABELS: dict[str, str] = {
    "llm": "Live LLM Draft",
    "fallback": "Deterministic Template Fallback",
    "cached": "Cached Draft",
}


def format_llm_summary_result(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize LLMSummarizeResponse fields cleanly for staff HITL display."""
    if not isinstance(payload, Mapping):
        raise ValueError("LLM summary payload must be a mapping.")
    ticket_number = _clean_optional_str(payload.get("ticket_number"))
    if not ticket_number:
        raise ValueError("LLM summary payload must include ticket_number.")

    raw_source = str(payload.get("source") or "unknown").strip().lower()
    source_label = _LLM_SOURCE_LABELS.get(raw_source, "AI Draft")

    sla_target_raw = payload.get("sla_target_hours")
    sla_target_hours = (
        int(sla_target_raw)
        if isinstance(sla_target_raw, (int, float)) and not isinstance(sla_target_raw, bool)
        else None
    )

    return {
        "ticket_number": ticket_number.upper(),
        "summary": str(payload.get("summary") or "").strip(),
        "urgency_banner": str(payload.get("urgency_banner") or "").strip(),
        "suggested_action": str(payload.get("suggested_action") or "").strip(),
        "suggested_reply": str(payload.get("suggested_reply") or "").strip(),
        "source": raw_source,
        "source_label": source_label,
        "sla_target_hours": sla_target_hours,
        "sla_deadline_display": _format_utc_display(
            payload.get("sla_deadline"), empty_label="N/A"
        ),
        "model_used": _clean_optional_str(payload.get("model_used")) or "unknown",
    }


def resolve_generated_draft_application(
    *,
    current_draft: Optional[str],
    last_generated_reply: Optional[str],
    incoming_suggested_reply: str,
) -> dict[str, Any]:
    """Decide whether an incoming AI reply can populate the editor or requires confirmation.

    Manually edited non-empty drafts are never silently overwritten.
    """
    incoming = (
        incoming_suggested_reply.strip()
        if isinstance(incoming_suggested_reply, str)
        else ""
    )
    curr = current_draft if isinstance(current_draft, str) else ""
    dirty = is_draft_dirty(curr, last_generated_reply)

    if dirty and curr.strip() != incoming:
        return {
            "action": "CONFIRM_REPLACE",
            "draft_text": curr,
            "needs_confirmation": True,
            "pending_suggested_reply": incoming,
        }

    return {
        "action": "APPLY",
        "draft_text": incoming,
        "needs_confirmation": False,
        "pending_suggested_reply": None,
    }


_LIFECYCLE_ACTION_METADATA: dict[str, dict[str, Any]] = {
    "assign": {
        "title": "Assign Ticket",
        "supervisor_only": True,
        "requires_confirmation": True,
        "confirmation_label": "I confirm assigning this ticket to the specified agent.",
        "warning_text": (
            "Supervisor-only operation (backend enforces 403 Forbidden for Agent keys). "
            "Transitions OPEN tickets to ASSIGNED and logs a TICKET_ASSIGNED audit event."
        ),
        "button_label": "Assign Ticket",
    },
    "priority_override": {
        "title": "Override Priority",
        "supervisor_only": True,
        "requires_confirmation": True,
        "confirmation_label": (
            "I confirm overriding ticket priority and recalculating active SLA deadlines."
        ),
        "warning_text": (
            "Supervisor-only operation (403 Forbidden for Agent keys). Preserves frozen "
            "Response SLA & historical breaches (Option A); narrowing a frozen Response SLA "
            "returns 409 Conflict."
        ),
        "button_label": "Apply Priority Override",
    },
    "escalate": {
        "title": "Escalate Ticket",
        "supervisor_only": False,
        "requires_confirmation": True,
        "confirmation_label": "I confirm escalating this ticket and logging the escalation reason.",
        "warning_text": (
            "Transitions active tickets to ESCALATED (including re-escalation). Changing priority "
            "during escalation is Supervisor-only (403 Forbidden if attempted by an Agent key)."
        ),
        "button_label": "Escalate Ticket",
    },
    "resolve": {
        "title": "Resolve Ticket",
        "supervisor_only": False,
        "requires_confirmation": True,
        "confirmation_label": (
            "I confirm this ticket is resolved and understand Resolution SLA will permanently freeze."
        ),
        "warning_text": (
            "Sets status to RESOLVED, locks resolved_at permanently, and freezes Resolution SLA."
        ),
        "button_label": "Resolve Ticket",
    },
    "close": {
        "title": "Close Ticket",
        "supervisor_only": False,
        "requires_confirmation": True,
        "confirmation_label": (
            "I confirm closing this RESOLVED ticket (disables all further active transitions)."
        ),
        "warning_text": (
            "Allowed only when ticket status is RESOLVED (backend returns 409 Conflict otherwise)."
        ),
        "button_label": "Close Ticket",
    },
}


def get_lifecycle_action_metadata() -> dict[str, dict[str, Any]]:
    """Return copy-safe UI metadata and confirmation guidance for Step 7.4.4 actions."""
    return {key: dict(meta) for key, meta in _LIFECYCLE_ACTION_METADATA.items()}


def build_escalate_priority_options(
    current_priority: Optional[str] = None,
    *,
    allow_priority_change: bool = False,
) -> list[dict[str, Any]]:
    """Build escalation priority options with safe ``None`` default ('Keep Current Priority').

    When ``allow_priority_change`` is False (Agent mode), returns only the ``None``
    option so Agents cannot accidentally submit ``new_priority``.
    """
    norm_current = (
        current_priority.strip().upper()
        if isinstance(current_priority, str) and current_priority.strip()
        else None
    )
    keep_label = (
        f"Keep Current Priority ({norm_current})"
        if norm_current
        else "Keep Current Priority"
    )
    options: list[dict[str, Any]] = [
        {"value": None, "label": keep_label, "is_current": True}
    ]
    if not allow_priority_change:
        return options

    for prio in WORKBENCH_PRIORITY_OPTIONS:
        if prio != norm_current:
            options.append({"value": prio, "label": prio, "is_current": False})
    return options


def format_lifecycle_action_receipt(
    action: str,
    updated_ticket: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract sanitized lifecycle confirmation receipt and latest audit event summary."""
    norm_action = str(action or "").strip().lower()
    if norm_action not in _LIFECYCLE_ACTION_METADATA:
        raise ValueError(
            f"Unsupported lifecycle action {action!r}; expected one of {tuple(_LIFECYCLE_ACTION_METADATA)}."
        )
    if not isinstance(updated_ticket, Mapping):
        raise ValueError("updated_ticket must be a mapping.")

    ticket_number = _clean_optional_str(updated_ticket.get("ticket_number"))
    if not ticket_number:
        raise ValueError("updated_ticket must include ticket_number.")

    status = str(updated_ticket.get("status") or "UNKNOWN").strip().upper()
    priority = str(updated_ticket.get("priority") or "UNKNOWN").strip().upper()
    raw_override = _clean_optional_str(updated_ticket.get("priority_override"))
    priority_override = raw_override.upper() if raw_override else None
    assigned_to = _clean_optional_str(updated_ticket.get("assigned_to")) or "Unassigned"

    resp_status = str(
        updated_ticket.get("response_sla_status") or "ON_TRACK"
    ).strip().upper()
    res_status = str(
        updated_ticket.get("resolution_sla_status") or "ON_TRACK"
    ).strip().upper()

    resp_frozen = bool(
        updated_ticket.get(
            "response_sla_frozen",
            updated_ticket.get("first_responded_at") is not None,
        )
    )
    res_frozen = bool(
        updated_ticket.get(
            "resolution_sla_frozen",
            updated_ticket.get("resolved_at") is not None
            or status in {"RESOLVED", "CLOSED"},
        )
    )

    events = format_timeline_entries(updated_ticket)["events"]
    latest_event = dict(events[-1]) if events else None
    latest_event_summary: Optional[str] = None
    if latest_event is not None:
        latest_event_summary = (
            f"{latest_event['event_type']}: {latest_event['old_value']} → "
            f"{latest_event['new_value']} (By {latest_event['triggered_by']} at "
            f"{latest_event['created_at_display']})"
        )

    return {
        "action": norm_action,
        "action_title": _LIFECYCLE_ACTION_METADATA[norm_action]["title"],
        "ticket_number": ticket_number.upper(),
        "status": status,
        "priority": priority,
        "priority_override": priority_override,
        "assigned_to": assigned_to,
        "response_sla_status": resp_status,
        "response_sla_frozen": resp_frozen,
        "resolution_sla_status": res_status,
        "resolution_sla_frozen": res_frozen,
        "latest_event": latest_event,
        "latest_event_summary": latest_event_summary,
    }
