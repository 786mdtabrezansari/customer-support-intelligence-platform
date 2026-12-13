"""
Routing Service Module
Customer Support Intelligence Platform

Pure deterministic business-rules and O(1) dual-SLA engine:
- Canonical domain enums (TicketPriority, Department, SLAStatus).
- Deterministic Category -> Department mapping (BRD FR-2.5).
- Strict priority override & predicted priority validation.
- Independent fail-closed Category and Priority confidence gates (0.65).
- Wall-clock Response & Resolution SLA deadline calculation and live O(1)
  lifecycle evaluation with permanent breach preservation on event freeze.

Architecture Note:
    Strictly decoupled from ML libraries (scikit-learn, joblib), databases,
    and web frameworks using only Python standard-library modules.
"""

from datetime import datetime, timedelta, timezone
from enum import Enum
import math
from typing import Any, Optional, Union


class TicketPriority(str, Enum):
    """Supported ticket priority levels per BRD FR-2.5 and SAD Section 4."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class Department(str, Enum):
    """Approved operational departments per BRD FR-2.5."""
    PAYMENTS = "PAYMENTS"
    LOGISTICS = "LOGISTICS"
    ACCOUNTS = "ACCOUNTS"
    TECHNICAL = "TECHNICAL"


class SLAStatus(str, Enum):
    """Dynamic SLA compliance states per BRD FR-3.2 and SAD Section 7."""
    ON_TRACK = "ON_TRACK"
    APPROACHING_DEADLINE = "APPROACHING_DEADLINE"
    BREACHED = "BREACHED"


# ==============================================================================
# CONFIGURATION & POLICY CONSTANTS
# ==============================================================================

DEFAULT_CONFIDENCE_THRESHOLD: float = 0.65
DEFAULT_APPROACHING_THRESHOLD_RATIO: float = 0.75

# Exact SLA wall-clock durations (BRD Section 5, FR-3.1)
SLA_POLICY_HOURS: dict[TicketPriority, dict[str, int]] = {
    TicketPriority.CRITICAL: {"response_hours": 1, "resolution_hours": 4},
    TicketPriority.HIGH: {"response_hours": 4, "resolution_hours": 12},
    TicketPriority.MEDIUM: {"response_hours": 12, "resolution_hours": 24},
    TicketPriority.LOW: {"response_hours": 24, "resolution_hours": 48},
}

# Deterministic 1-to-1 mapping for the 6 BRD categories (support_tickets_10k.csv)
CATEGORY_DEPARTMENT_MAP: dict[str, Department] = {
    "PAYMENT": Department.PAYMENTS,
    "REFUND": Department.PAYMENTS,
    "DELIVERY": Department.LOGISTICS,
    "CANCELLATION": Department.LOGISTICS,
    "ACCOUNT": Department.ACCOUNTS,
    "TECHNICAL": Department.TECHNICAL,
}

_SLA_SEVERITY_RANK: dict[SLAStatus, int] = {
    SLAStatus.ON_TRACK: 0,
    SLAStatus.APPROACHING_DEADLINE: 1,
    SLAStatus.BREACHED: 2,
}


# ==============================================================================
# VALIDATION & TIMEZONE HELPERS
# ==============================================================================

def _validate_probability(
    value: Optional[float],
    field_name: str,
    allow_none: bool = False,
) -> Optional[float]:
    """Validate that a probability or threshold lies strictly within [0.0, 1.0]."""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} cannot be None; expected a float in [0.0, 1.0].")

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"Invalid {field_name}: {value!r} ({type(value).__name__}). Expected float in [0.0, 1.0]."
        )

    numeric = float(value)
    if math.isnan(numeric) or math.isinf(numeric) or not (0.0 <= numeric <= 1.0):
        raise ValueError(f"{field_name} must be between 0.0 and 1.0, got {value!r}.")

    return numeric


def _parse_priority(
    value: Optional[Union[str, TicketPriority]],
    field_name: str,
) -> Optional[TicketPriority]:
    """Strictly parse a priority string or TicketPriority enum; reject invalid values."""
    if value is None:
        return None

    if isinstance(value, TicketPriority):
        return value

    if isinstance(value, str):
        clean_val = value.strip().upper()
        try:
            return TicketPriority(clean_val)
        except ValueError:
            valid = [p.value for p in TicketPriority]
            raise ValueError(f"Invalid {field_name}: '{value}'. Must be one of {valid}.")

    raise ValueError(
        f"Invalid {field_name} type: {type(value).__name__}. Expected str or TicketPriority."
    )


def _ensure_utc(dt: Optional[datetime]) -> datetime:
    """Normalize None, naive datetimes, or offset-aware datetimes to UTC."""
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


# ==============================================================================
# ROUTING & CONFIDENCE SAFEGUARDS
# ==============================================================================

def validate_priority_override(
    priority_override: Optional[Union[str, TicketPriority]],
) -> Optional[TicketPriority]:
    """
    Strictly validate an optional supervisor priority override.
    Raises ValueError on invalid values so typos never fail silently.
    """
    return _parse_priority(priority_override, "priority_override")


def should_require_human_review(
    category_confidence: Optional[float],
    priority_confidence: Optional[float],
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> bool:
    """
    Evaluate independent Category and Priority confidence gates (fail-closed).
    Returns True if either confidence score is missing (None) or below threshold.
    """
    threshold = _validate_probability(confidence_threshold, "confidence_threshold", allow_none=False)
    cat_conf = _validate_probability(category_confidence, "category_confidence", allow_none=True)
    prio_conf = _validate_probability(priority_confidence, "priority_confidence", allow_none=True)

    return (
        cat_conf is None
        or prio_conf is None
        or cat_conf < threshold
        or prio_conf < threshold
    )


def assign_department(
    category: Optional[str],
    category_confidence: Optional[float] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> Department:
    """
    Deterministically route a ticket to an operational department.
    Fails closed to Department.TECHNICAL if category_confidence is missing or below threshold.
    """
    threshold = _validate_probability(confidence_threshold, "confidence_threshold", allow_none=False)
    cat_conf = _validate_probability(category_confidence, "category_confidence", allow_none=True)

    if cat_conf is None or cat_conf < threshold:
        return Department.TECHNICAL

    if not category or not isinstance(category, str) or not category.strip():
        return Department.TECHNICAL

    clean_category = category.strip().upper()
    return CATEGORY_DEPARTMENT_MAP.get(clean_category, Department.TECHNICAL)


def assign_priority(
    predicted_priority: Optional[Union[str, TicketPriority]] = None,
    category_confidence: Optional[float] = None,
    priority_confidence: Optional[float] = None,
    priority_override: Optional[Union[str, TicketPriority]] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> TicketPriority:
    """
    Resolve final ticket priority using strict override validation, an independent
    fail-closed priority confidence gate, and strict predicted_priority validation.
    """
    threshold = _validate_probability(confidence_threshold, "confidence_threshold", allow_none=False)
    _ = _validate_probability(category_confidence, "category_confidence", allow_none=True)
    prio_conf = _validate_probability(priority_confidence, "priority_confidence", allow_none=True)

    validated_override = validate_priority_override(priority_override)
    parsed_predicted = _parse_priority(predicted_priority, "predicted_priority")

    if validated_override is not None:
        return validated_override

    if prio_conf is None or prio_conf < threshold:
        return TicketPriority.MEDIUM

    if parsed_predicted is None:
        raise ValueError(
            "predicted_priority cannot be None when priority confidence meets the threshold "
            "and no priority_override is provided."
        )

    return parsed_predicted


# ==============================================================================
# DUAL DYNAMIC SLA ENGINE (O(1))
# ==============================================================================

def get_sla_durations(priority: TicketPriority) -> dict[str, int]:
    """Retrieve documented SLA response and resolution target hours for a priority."""
    validated = _parse_priority(priority, "priority")
    if validated is None:
        raise ValueError("priority cannot be None.")
    return dict(SLA_POLICY_HOURS[validated])


def calculate_sla_deadlines(
    priority: TicketPriority,
    created_at: Optional[datetime] = None,
) -> dict[str, datetime]:
    """
    Calculate UTC Response and Resolution SLA deadlines from ticket creation time.
    """
    created_utc = _ensure_utc(created_at)
    durations = get_sla_durations(priority)
    return {
        "sla_response_deadline": created_utc + timedelta(hours=durations["response_hours"]),
        "sla_resolution_deadline": created_utc + timedelta(hours=durations["resolution_hours"]),
    }


def _evaluate_single_sla(
    created_utc: datetime,
    deadline_utc: datetime,
    event_timestamp: Optional[datetime],
    now_utc: datetime,
    approaching_ratio: float,
) -> dict[str, Any]:
    """
    Evaluate compliance status, breach flag, and freeze state for a single SLA deadline.
    Freezes permanently at event_timestamp once recorded without erasing historical breaches.
    """
    if deadline_utc < created_utc:
        raise ValueError("SLA deadline cannot be earlier than created_at.")

    ref_time = _ensure_utc(event_timestamp) if event_timestamp is not None else now_utc
    total_seconds = (deadline_utc - created_utc).total_seconds()
    elapsed_seconds = max(0.0, (ref_time - created_utc).total_seconds())

    if total_seconds <= 0:
        ratio = 1.0 if ref_time >= deadline_utc else 0.0
    else:
        ratio = elapsed_seconds / total_seconds

    breached = ref_time >= deadline_utc
    if breached:
        status = SLAStatus.BREACHED
    elif ratio >= approaching_ratio:
        status = SLAStatus.APPROACHING_DEADLINE
    else:
        status = SLAStatus.ON_TRACK

    remaining_minutes = round((deadline_utc - ref_time).total_seconds() / 60.0, 2)
    return {
        "status": status,
        "breached": breached,
        "elapsed_ratio": round(ratio, 4),
        "remaining_minutes": remaining_minutes,
        "is_frozen": event_timestamp is not None,
    }


def evaluate_sla_status(
    created_at: datetime,
    sla_response_deadline: datetime,
    sla_resolution_deadline: datetime,
    first_responded_at: Optional[datetime] = None,
    resolved_at: Optional[datetime] = None,
    now: Optional[datetime] = None,
    approaching_threshold_ratio: float = DEFAULT_APPROACHING_THRESHOLD_RATIO,
) -> dict[str, Any]:
    """
    Independently evaluate Response SLA and Resolution SLA in O(1) time.
    Normalizes all datetimes to UTC and preserves historical breaches after freezing.
    """
    if (
        isinstance(approaching_threshold_ratio, bool)
        or not isinstance(approaching_threshold_ratio, (int, float))
        or math.isnan(float(approaching_threshold_ratio))
        or not (0.0 < float(approaching_threshold_ratio) < 1.0)
    ):
        raise ValueError(
            f"approaching_threshold_ratio must be strictly between 0.0 and 1.0, "
            f"got {approaching_threshold_ratio!r}."
        )

    created_utc = _ensure_utc(created_at)
    resp_deadline_utc = _ensure_utc(sla_response_deadline)
    res_deadline_utc = _ensure_utc(sla_resolution_deadline)
    now_utc = _ensure_utc(now)
    ratio_threshold = float(approaching_threshold_ratio)

    resp_eval = _evaluate_single_sla(
        created_utc=created_utc,
        deadline_utc=resp_deadline_utc,
        event_timestamp=first_responded_at,
        now_utc=now_utc,
        approaching_ratio=ratio_threshold,
    )
    res_eval = _evaluate_single_sla(
        created_utc=created_utc,
        deadline_utc=res_deadline_utc,
        event_timestamp=resolved_at,
        now_utc=now_utc,
        approaching_ratio=ratio_threshold,
    )

    # Active queue status: if resolved -> locked to resolution SLA;
    # if unresponded -> worst of (response, resolution); else -> resolution SLA.
    if resolved_at is not None or first_responded_at is not None:
        overall_status = res_eval["status"]
    else:
        overall_status = (
            resp_eval["status"]
            if _SLA_SEVERITY_RANK[resp_eval["status"]] >= _SLA_SEVERITY_RANK[res_eval["status"]]
            else res_eval["status"]
        )

    return {
        "sla_status": overall_status,
        "response_sla_status": resp_eval["status"],
        "response_sla_breached": resp_eval["breached"],
        "response_elapsed_ratio": resp_eval["elapsed_ratio"],
        "response_remaining_minutes": resp_eval["remaining_minutes"],
        "response_sla_frozen": resp_eval["is_frozen"],
        "resolution_sla_status": res_eval["status"],
        "resolution_sla_breached": res_eval["breached"],
        "resolution_elapsed_ratio": res_eval["elapsed_ratio"],
        "resolution_remaining_minutes": res_eval["remaining_minutes"],
        "resolution_sla_frozen": res_eval["is_frozen"],
    }


def route_ticket(
    category: Optional[str],
    predicted_priority: Optional[Union[str, TicketPriority]] = None,
    category_confidence: Optional[float] = None,
    priority_confidence: Optional[float] = None,
    priority_override: Optional[Union[str, TicketPriority]] = None,
    created_at: Optional[datetime] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """
    Orchestrate deterministic routing, fail-closed confidence safeguards,
    and initial Response/Resolution SLA deadlines and status.
    """
    created_utc = _ensure_utc(created_at)

    priority = assign_priority(
        predicted_priority=predicted_priority,
        category_confidence=category_confidence,
        priority_confidence=priority_confidence,
        priority_override=priority_override,
        confidence_threshold=confidence_threshold,
    )
    department = assign_department(
        category=category,
        category_confidence=category_confidence,
        confidence_threshold=confidence_threshold,
    )
    human_review = should_require_human_review(
        category_confidence=category_confidence,
        priority_confidence=priority_confidence,
        confidence_threshold=confidence_threshold,
    )

    deadlines = calculate_sla_deadlines(priority=priority, created_at=created_utc)
    durations = get_sla_durations(priority)
    sla_eval = evaluate_sla_status(
        created_at=created_utc,
        sla_response_deadline=deadlines["sla_response_deadline"],
        sla_resolution_deadline=deadlines["sla_resolution_deadline"],
        now=created_utc,
    )

    return {
        "priority": priority,
        "department": department,
        "requires_human_review": human_review,
        "sla_response_deadline": deadlines["sla_response_deadline"],
        "sla_resolution_deadline": deadlines["sla_resolution_deadline"],
        "response_hours": durations["response_hours"],
        "resolution_hours": durations["resolution_hours"],
        "sla_status": sla_eval["sla_status"],
        "response_sla_status": sla_eval["response_sla_status"],
        "resolution_sla_status": sla_eval["resolution_sla_status"],
    }
