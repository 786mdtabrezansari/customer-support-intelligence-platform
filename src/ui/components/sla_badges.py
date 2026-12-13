"""SLA badge, urgency, and human-review formatting helpers (Phase 7 Step 7.1).

Pure presentation helpers with zero backend service, database, or ML imports.
"""

from __future__ import annotations

from datetime import datetime, timezone
import html
from typing import Optional, Union

_SLA_SPECS: dict[str, dict[str, str]] = {
    "ON_TRACK": {
        "label": "On Track",
        "emoji": "🟢",
        "color": "#166534",
        "bg_color": "#DCFCE7",
    },
    "APPROACHING_DEADLINE": {
        "label": "Approaching SLA",
        "emoji": "🟡",
        "color": "#854D0E",
        "bg_color": "#FEF9C3",
    },
    "APPROACHING": {
        "label": "Approaching SLA",
        "emoji": "🟡",
        "color": "#854D0E",
        "bg_color": "#FEF9C3",
    },
    "BREACHED": {
        "label": "SLA Breached",
        "emoji": "🔴",
        "color": "#991B1B",
        "bg_color": "#FEE2E2",
    },
    "MET": {
        "label": "SLA Met",
        "emoji": "🔵",
        "color": "#1E40AF",
        "bg_color": "#DBEAFE",
    },
}

_DEFAULT_SLA_SPEC: dict[str, str] = {
    "label": "Unknown",
    "emoji": "⚪",
    "color": "#374151",
    "bg_color": "#F3F4F6",
}

_PRIORITY_SPECS: dict[str, dict[str, str]] = {
    "CRITICAL": {
        "label": "Critical",
        "emoji": "🚨",
        "color": "#991B1B",
        "bg_color": "#FEE2E2",
    },
    "HIGH": {
        "label": "High",
        "emoji": "🟠",
        "color": "#9A3412",
        "bg_color": "#FFEDD5",
    },
    "MEDIUM": {
        "label": "Medium",
        "emoji": "🟡",
        "color": "#854D0E",
        "bg_color": "#FEF9C3",
    },
    "LOW": {
        "label": "Low",
        "emoji": "🟢",
        "color": "#166534",
        "bg_color": "#DCFCE7",
    },
}

_FROZEN_STATUSES: frozenset[str] = frozenset({"RESOLVED", "CLOSED"})


def parse_iso_datetime(value: Optional[Union[str, datetime]]) -> Optional[datetime]:
    """Parse an ISO-8601 string or datetime into a UTC-aware datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        if cleaned.endswith("Z"):
            cleaned = f"{cleaned[:-1]}+00:00"
        dt = datetime.fromisoformat(cleaned)
    else:
        raise TypeError(f"Expected datetime, ISO string, or None; got {type(value).__name__}.")

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_sla_badge_spec(sla_status: Optional[str]) -> dict[str, str]:
    """Return normalized label, emoji, and colors for an SLA status string."""
    normalized = (sla_status or "").strip().upper()
    spec = _SLA_SPECS.get(normalized, _DEFAULT_SLA_SPEC)
    return {"status": normalized or "UNKNOWN", **spec}


def get_priority_badge_spec(priority: Optional[str]) -> dict[str, str]:
    """Return normalized label, emoji, and colors for a ticket priority."""
    normalized = (priority or "").strip().upper()
    spec = _PRIORITY_SPECS.get(normalized, _DEFAULT_SLA_SPEC)
    return {"priority": normalized or "UNKNOWN", **spec}


def _format_duration_compact(total_seconds: float) -> str:
    """Format a non-negative duration in seconds as a concise human string."""
    whole_seconds = max(0, int(total_seconds))
    if whole_seconds < 60:
        return "<1m"
    minutes_total = whole_seconds // 60
    days, rem_minutes = divmod(minutes_total, 24 * 60)
    hours, minutes = divmod(rem_minutes, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes and not days:
        parts.append(f"{minutes}m")
    return " ".join(parts) if parts else "<1m"


def format_sla_countdown(
    sla_due_at: Optional[Union[str, datetime]],
    *,
    sla_status: Optional[str] = None,
    status: Optional[str] = None,
    resolved_at: Optional[Union[str, datetime]] = None,
    now: Optional[datetime] = None,
) -> str:
    """Format live SLA remaining/overdue time or frozen completion state."""
    norm_sla = (sla_status or "").strip().upper()
    norm_status = (status or "").strip().upper()
    is_frozen = (
        norm_sla == "MET"
        or norm_status in _FROZEN_STATUSES
        or resolved_at is not None
    )
    if is_frozen:
        if norm_sla == "BREACHED":
            return "SLA Breached (Frozen)"
        return "SLA Met (Frozen)"

    due_dt = parse_iso_datetime(sla_due_at)
    if due_dt is None:
        return "No SLA deadline"

    current = parse_iso_datetime(now) if now is not None else datetime.now(timezone.utc)
    assert current is not None
    delta_seconds = (due_dt - current).total_seconds()
    if delta_seconds >= 0:
        return f"{_format_duration_compact(delta_seconds)} remaining"
    return f"Overdue by {_format_duration_compact(abs(delta_seconds))}"


def format_sla_badge_text(
    sla_status: Optional[str],
    sla_due_at: Optional[Union[str, datetime]] = None,
    *,
    status: Optional[str] = None,
    resolved_at: Optional[Union[str, datetime]] = None,
    now: Optional[datetime] = None,
) -> str:
    """Format a plain-text SLA badge + countdown for tables and Markdown."""
    spec = get_sla_badge_spec(sla_status)
    countdown = format_sla_countdown(
        sla_due_at,
        sla_status=sla_status,
        status=status,
        resolved_at=resolved_at,
        now=now,
    )
    return f"{spec['emoji']} {spec['label']} — {countdown}"


def render_sla_badge_html(
    sla_status: Optional[str],
    sla_due_at: Optional[Union[str, datetime]] = None,
    *,
    status: Optional[str] = None,
    resolved_at: Optional[Union[str, datetime]] = None,
    now: Optional[datetime] = None,
) -> str:
    """Render an HTML-escaped pill badge showing SLA state and countdown."""
    spec = get_sla_badge_spec(sla_status)
    countdown = format_sla_countdown(
        sla_due_at,
        sla_status=sla_status,
        status=status,
        resolved_at=resolved_at,
        now=now,
    )
    label_escaped = html.escape(f"{spec['emoji']} {spec['label']} · {countdown}")
    return (
        f"<span style=\"display:inline-block;padding:2px 10px;border-radius:999px;"
        f"font-size:0.85rem;font-weight:600;color:{spec['color']};"
        f"background-color:{spec['bg_color']};\">{label_escaped}</span>"
    )


def format_priority_badge_text(priority: Optional[str]) -> str:
    """Format a plain-text urgency/priority badge."""
    spec = get_priority_badge_spec(priority)
    return f"{spec['emoji']} {spec['label']}"


def format_human_review_badge(
    requires_human_review: bool,
    confidence: Optional[float] = None,
) -> str:
    """Format triage review status without introducing sentiment labels."""
    pct = f" ({round(confidence * 100)}%)" if confidence is not None else ""
    if requires_human_review:
        return f"⚠️ Human Review Required{pct}"
    return f"✅ Auto-Triaged{pct}"
