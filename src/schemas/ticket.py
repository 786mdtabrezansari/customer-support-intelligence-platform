"""
Ticket, Customer, Lifecycle & Analytics Schemas
Customer Support Intelligence Platform

Pydantic v2 contracts aligned with BRD.md, SAD.md, Phase 4 routing/SLA enums,
and Phase 5 TicketService serialization (without sentiment fields).
"""

from datetime import datetime
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.database.models import MessageSenderType, TicketEventType, TicketStatus
from src.ml.preprocessing import clean_ticket_text
from src.services.routing_service import Department, SLAStatus, TicketPriority

ChannelType = Literal["WEB", "EMAIL", "CHAT", "WHATSAPP"]

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_TICKET_NUMBER_RE = re.compile(r"^CS-\d+$")


def _normalize_and_validate_email(value: str, field_name: str = "email") -> str:
    """Normalize email to stripped lowercase and validate basic address format."""
    normalized = value.strip().lower()
    if not _EMAIL_RE.match(normalized):
        raise ValueError(f"{field_name} must be a valid email address.")
    return normalized


def _normalize_optional_blank(value: Any) -> Any:
    """Convert blank/whitespace strings to None for optional fields."""
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return value


def _normalize_upper_enum(value: Any) -> Any:
    """Normalize non-empty string enum inputs to stripped uppercase."""
    if isinstance(value, str):
        stripped = value.strip().upper()
        return stripped if stripped else None
    return value


class CustomerSummary(BaseModel):
    """Customer summary nested inside ticket responses."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: str
    phone: Optional[str] = None


class TicketCreateRequest(BaseModel):
    """
    Request payload for POST /api/v1/tickets.
    Rejects unknown fields, normalizes email/channel/priority, and validates
    subject/description via clean_ticket_text() so punctuation-only input returns 422.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customer_name: str = Field(..., min_length=1, max_length=150)
    customer_email: str = Field(..., min_length=3, max_length=255)
    customer_phone: Optional[str] = Field(default=None, max_length=30)
    subject: str = Field(..., min_length=1, max_length=255)
    description: str = Field(..., min_length=1, max_length=10000)
    channel: ChannelType = "WEB"
    priority_override: Optional[TicketPriority] = None

    @field_validator("customer_phone", mode="before")
    @classmethod
    def normalize_phone(cls, value: Any) -> Optional[str]:
        return _normalize_optional_blank(value)

    @field_validator("customer_email")
    @classmethod
    def validate_email_format(cls, value: str) -> str:
        return _normalize_and_validate_email(value, "customer_email")

    @field_validator("channel", mode="before")
    @classmethod
    def normalize_channel(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("priority_override", mode="before")
    @classmethod
    def normalize_priority_override(cls, value: Any) -> Any:
        return _normalize_upper_enum(value)

    @model_validator(mode="after")
    def validate_meaningful_text(self) -> "TicketCreateRequest":
        """Reject punctuation-only or non-alphanumeric ticket submissions cleanly."""
        if not clean_ticket_text(self.subject, self.description):
            raise ValueError(
                "Ticket subject and description contain no valid content after preprocessing."
            )
        return self


class TicketAssignRequest(BaseModel):
    """Supervisor request payload to assign a ticket to a target agent."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    agent_name: str = Field(..., min_length=1, max_length=120)
    notes: Optional[str] = Field(default=None, max_length=1000)

    @field_validator("notes", mode="before")
    @classmethod
    def normalize_notes(cls, value: Any) -> Optional[str]:
        return _normalize_optional_blank(value)


class TicketReplyRequest(BaseModel):
    """Staff request payload to post an agent reply (author derived server-side)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message_body: str = Field(..., min_length=1, max_length=10000)


class TicketPriorityOverrideRequest(BaseModel):
    """Supervisor-only request payload to override ticket priority."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    new_priority: TicketPriority
    reason: Optional[str] = Field(default=None, max_length=1000)

    @field_validator("new_priority", mode="before")
    @classmethod
    def normalize_new_priority(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("reason", mode="before")
    @classmethod
    def normalize_reason(cls, value: Any) -> Optional[str]:
        return _normalize_optional_blank(value)


class TicketEscalateRequest(BaseModel):
    """Staff request payload to escalate a ticket (new_priority gated to supervisors)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    reason: str = Field(..., min_length=1, max_length=1000)
    new_priority: Optional[TicketPriority] = None

    @field_validator("new_priority", mode="before")
    @classmethod
    def normalize_new_priority(cls, value: Any) -> Any:
        return _normalize_upper_enum(value)


class TicketResolveRequest(BaseModel):
    """Staff request payload to resolve an active ticket."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    resolution_note: Optional[str] = Field(default=None, max_length=2000)

    @field_validator("resolution_note", mode="before")
    @classmethod
    def normalize_note(cls, value: Any) -> Optional[str]:
        return _normalize_optional_blank(value)


class TicketCloseRequest(BaseModel):
    """Staff request payload to close a RESOLVED ticket."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    notes: Optional[str] = Field(default=None, max_length=1000)

    @field_validator("notes", mode="before")
    @classmethod
    def normalize_notes(cls, value: Any) -> Optional[str]:
        return _normalize_optional_blank(value)


class TicketMessageResponse(BaseModel):
    """Serialized conversation message entry."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    sender_type: MessageSenderType
    message_body: str
    created_at: datetime


class TicketEventResponse(BaseModel):
    """Serialized immutable audit event entry (ADR 0007)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    event_type: TicketEventType
    old_value: Optional[str] = None
    new_value: Optional[str] = None
    triggered_by: Optional[str] = None
    notes: Optional[str] = None
    created_at: datetime


class TicketResponse(BaseModel):
    """
    Ticket summary response matching TicketService._serialize_ticket().
    Supports breached SLA ratios (>= 1.0) and negative remaining minutes.
    """

    model_config = ConfigDict(from_attributes=True)

    id: int
    ticket_number: str
    customer_id: int
    customer: Optional[CustomerSummary] = None
    subject: str
    description: str
    channel: str
    predicted_category: str
    predicted_priority: TicketPriority
    priority: TicketPriority
    priority_override: Optional[TicketPriority] = None
    department: Department
    category_confidence: float = Field(..., ge=0.0, le=1.0)
    priority_confidence: float = Field(..., ge=0.0, le=1.0)
    requires_human_review: bool
    status: TicketStatus
    assigned_to: Optional[str] = None
    sla_response_deadline: datetime
    sla_resolution_deadline: datetime
    first_responded_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None
    sla_status: SLAStatus
    response_sla_status: SLAStatus
    response_sla_breached: bool
    response_elapsed_ratio: float = Field(..., ge=0.0)
    response_remaining_minutes: float
    response_sla_frozen: bool
    resolution_sla_status: SLAStatus
    resolution_sla_breached: bool
    resolution_elapsed_ratio: float = Field(..., ge=0.0)
    resolution_remaining_minutes: float
    resolution_sla_frozen: bool
    llm_summary: Optional[str] = None
    suggested_response: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    inference_latency_ms: Optional[float] = None


class TicketDetailResponse(TicketResponse):
    """Detailed ticket response including conversation thread and audit events."""

    messages: list[TicketMessageResponse] = Field(default_factory=list)
    events: list[TicketEventResponse] = Field(default_factory=list)


class CustomerTicketStatusRequest(BaseModel):
    """
    Public customer status lookup request requiring both CS-XXXXX ticket_number
    and matching customer_email (interim ownership check, not full ADR 0005 auth).
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    ticket_number: str = Field(..., min_length=4, max_length=30)
    customer_email: str = Field(..., min_length=3, max_length=255)

    @field_validator("ticket_number")
    @classmethod
    def validate_ticket_number_format(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not _TICKET_NUMBER_RE.match(normalized):
            raise ValueError("ticket_number must follow CS-XXXXX format (e.g., CS-10001).")
        return normalized

    @field_validator("customer_email")
    @classmethod
    def validate_email_format(cls, value: str) -> str:
        return _normalize_and_validate_email(value, "customer_email")


class CustomerTicketStatusResponse(BaseModel):
    """
    Sanitized customer-safe ticket status payload.
    Explicitly excludes internal ML scores/predictions, human-review flags,
    assigned_to, audit events, LLM summaries, suggested responses, and customer PII.
    """

    model_config = ConfigDict(from_attributes=True)

    ticket_number: str
    subject: str
    channel: str
    status: TicketStatus
    priority: TicketPriority
    department: Department
    sla_status: SLAStatus
    sla_response_deadline: datetime
    sla_resolution_deadline: datetime
    first_responded_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime
    messages: list[TicketMessageResponse] = Field(default_factory=list)


class TicketFilterParams(BaseModel):
    """Query parameter schema for paginated ticket queue listing."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: Optional[TicketStatus] = None
    priority: Optional[TicketPriority] = None
    department: Optional[Department] = None
    sla_status: Optional[SLAStatus] = None
    requires_human_review: Optional[bool] = None
    customer_id: Optional[int] = Field(default=None, ge=1)
    assigned_to: Optional[str] = Field(default=None, max_length=120)
    search: Optional[str] = Field(default=None, max_length=120)
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0)

    @field_validator("status", "priority", "department", "sla_status", mode="before")
    @classmethod
    def normalize_enum_filters(cls, value: Any) -> Any:
        return _normalize_upper_enum(value)

    @field_validator("assigned_to", "search", mode="before")
    @classmethod
    def normalize_text_filters(cls, value: Any) -> Optional[str]:
        return _normalize_optional_blank(value)


class TicketListResponse(BaseModel):
    """Paginated queue listing response matching TicketService.list_tickets()."""

    total: int
    limit: int
    offset: int
    items: list[TicketResponse]


class TicketAnalyticsResponse(BaseModel):
    """Operational metrics response matching TicketService.get_analytics_summary()."""

    total_tickets: int
    open_tickets: int
    high_critical_open: int
    live_sla_counts: dict[str, int]
    by_status: dict[str, int]
    by_priority: dict[str, int]
    by_department: dict[str, int]
    by_category: dict[str, int]
    mttr_hours: Optional[float] = None
    mttr_by_category: dict[str, float] = Field(default_factory=dict)
    mttr_by_department: dict[str, float] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """System readiness response for GET /health."""

    status: Literal["ok", "degraded"]
    app_name: str
    api_version: str
    environment: str
    database_connected: bool
    models_loaded: bool


class APIErrorResponse(BaseModel):
    """Standard JSON error payload returned by API exception handlers."""

    detail: str
