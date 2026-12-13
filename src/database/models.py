"""
ORM Models Module
Customer Support Intelligence Platform

Defines the five relational SQLAlchemy 2.0 tables aligned with SAD Section 4,
ADR 0002, ADR 0007, and Phase 4 routing/SLA decisions (excluding sentiment):
1. Customer (customers)
2. Ticket (tickets)
3. TicketMessage (ticket_messages)
4. TicketEvent (ticket_events) - immutable lifecycle audit log
5. ModelEvaluation (model_evaluations)

Design & ADR Conflict Notes:
- Primary Keys (SAD vs. ADR 0007): SAD Section 4 specifies SERIAL (Integer) PKs,
  whereas ADR 0007 illustrates UUID PKs with a users table FK. Per approved
  project decision, all five tables use Integer autoincrement PKs and store
  assigned_to / triggered_by as lightweight nullable String columns until/unless
  full user authentication is introduced.
- Cascade & Audit Protection: All foreign keys (Customer->Ticket, Ticket->TicketMessage,
  Ticket->TicketEvent) use ondelete="RESTRICT" with passive_deletes=True and no ORM
  delete/delete-orphan cascades so immutable audit history and operational tickets
  cannot be silently deleted through cascade operations.
- Independent Enum Decoupling: Schema CheckConstraints enforce approved Priority,
  Department, and SLAStatus string values directly without importing
  src/services/routing_service.py, preventing DB-to-service coupling.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    false,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.session import Base


def _utc_now() -> datetime:
    """Return timezone-aware current UTC timestamp."""
    return datetime.now(timezone.utc)


class TicketStatus(str, Enum):
    """Ticket lifecycle states per BRD Section 4.2 state machine."""

    OPEN = "OPEN"
    ASSIGNED = "ASSIGNED"
    IN_PROGRESS = "IN_PROGRESS"
    ESCALATED = "ESCALATED"
    RESOLVED = "RESOLVED"
    CLOSED = "CLOSED"


class MessageSenderType(str, Enum):
    """Valid message authors per SAD Section 4."""

    CUSTOMER = "CUSTOMER"
    AGENT = "AGENT"


class TicketEventType(str, Enum):
    """Immutable audit event types per ADR 0007."""

    TICKET_CREATED = "TICKET_CREATED"
    TICKET_ASSIGNED = "TICKET_ASSIGNED"
    STATUS_CHANGE = "STATUS_CHANGE"
    PRIORITY_OVERRIDE = "PRIORITY_OVERRIDE"
    AGENT_REPLY = "AGENT_REPLY"
    ESCALATED = "ESCALATED"
    RESOLVED = "RESOLVED"
    CLOSED = "CLOSED"


class Customer(Base):
    """Customer profile linked 1-to-many with support tickets."""

    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    email: Mapped[str] = mapped_column(String(255), nullable=False, unique=True, index=True)
    phone: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        server_default=func.now(),
    )

    # No delete/delete-orphan cascade: customers with ticket history are protected by RESTRICT.
    tickets: Mapped[list["Ticket"]] = relationship(
        "Ticket",
        back_populates="customer",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<Customer id={self.id} email={self.email!r}>"


class Ticket(Base):
    """
    Core support ticket storing ML predictions, independent confidence scores,
    effective priority/override, deterministic department, and dual SLA state.
    """

    __tablename__ = "tickets"
    __table_args__ = (
        CheckConstraint(
            "category_confidence >= 0.0 AND category_confidence <= 1.0",
            name="valid_category_confidence",
        ),
        CheckConstraint(
            "priority_confidence >= 0.0 AND priority_confidence <= 1.0",
            name="valid_priority_confidence",
        ),
        CheckConstraint(
            "predicted_priority IN ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW')",
            name="valid_predicted_priority",
        ),
        CheckConstraint(
            "priority IN ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW')",
            name="valid_priority",
        ),
        CheckConstraint(
            "priority_override IS NULL OR priority_override IN ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW')",
            name="valid_priority_override",
        ),
        CheckConstraint(
            "department IN ('PAYMENTS', 'LOGISTICS', 'ACCOUNTS', 'TECHNICAL')",
            name="valid_department",
        ),
        CheckConstraint(
            "status IN ('OPEN', 'ASSIGNED', 'IN_PROGRESS', 'ESCALATED', 'RESOLVED', 'CLOSED')",
            name="valid_status",
        ),
        CheckConstraint(
            "sla_status IN ('ON_TRACK', 'APPROACHING_DEADLINE', 'BREACHED')",
            name="valid_sla_status",
        ),
        CheckConstraint(
            "response_sla_status IN ('ON_TRACK', 'APPROACHING_DEADLINE', 'BREACHED')",
            name="valid_response_sla_status",
        ),
        CheckConstraint(
            "resolution_sla_status IN ('ON_TRACK', 'APPROACHING_DEADLINE', 'BREACHED')",
            name="valid_resolution_sla_status",
        ),
        CheckConstraint(
            "sla_resolution_deadline >= sla_response_deadline",
            name="valid_sla_deadlines_order",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # Generated from database-assigned ID (e.g., CS-10001) inside the creation transaction.
    ticket_number: Mapped[str] = mapped_column(String(30), nullable=False, unique=True, index=True)
    customer_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("customers.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    subject: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    channel: Mapped[str] = mapped_column(
        String(30), nullable=False, default="WEB", server_default="WEB"
    )

    predicted_category: Mapped[str] = mapped_column(String(80), nullable=False)
    predicted_priority: Mapped[str] = mapped_column(String(20), nullable=False)
    priority: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    priority_override: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    department: Mapped[str] = mapped_column(String(80), nullable=False, index=True)

    category_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    priority_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    requires_human_review: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false(), index=True
    )

    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default=TicketStatus.OPEN.value,
        server_default=TicketStatus.OPEN.value,
        index=True,
    )
    assigned_to: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)

    sla_status: Mapped[str] = mapped_column(
        String(30), nullable=False, default="ON_TRACK", server_default="ON_TRACK", index=True
    )
    response_sla_status: Mapped[str] = mapped_column(
        String(30), nullable=False, default="ON_TRACK", server_default="ON_TRACK"
    )
    resolution_sla_status: Mapped[str] = mapped_column(
        String(30), nullable=False, default="ON_TRACK", server_default="ON_TRACK"
    )

    sla_response_deadline: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    sla_resolution_deadline: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    first_responded_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    resolved_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    llm_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    suggested_response: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
        server_default=func.now(),
    )

    customer: Mapped["Customer"] = relationship("Customer", back_populates="tickets")
    # Preserve messages & immutable audit events: no delete/delete-orphan cascades.
    messages: Mapped[list["TicketMessage"]] = relationship(
        "TicketMessage",
        back_populates="ticket",
        order_by="TicketMessage.created_at",
        passive_deletes=True,
    )
    events: Mapped[list["TicketEvent"]] = relationship(
        "TicketEvent",
        back_populates="ticket",
        order_by="TicketEvent.created_at",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"<Ticket id={self.id} number={self.ticket_number!r} "
            f"priority={self.priority!r} status={self.status!r}>"
        )


class TicketMessage(Base):
    """Customer and agent conversation entries attached to a ticket."""

    __tablename__ = "ticket_messages"
    __table_args__ = (
        CheckConstraint(
            "sender_type IN ('CUSTOMER', 'AGENT')",
            name="valid_sender_type",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("tickets.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    sender_type: Mapped[str] = mapped_column(String(20), nullable=False)
    message_body: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        server_default=func.now(),
    )

    ticket: Mapped["Ticket"] = relationship("Ticket", back_populates="messages")

    def __repr__(self) -> str:
        return f"<TicketMessage id={self.id} ticket_id={self.ticket_id} sender={self.sender_type!r}>"


class TicketEvent(Base):
    """
    Immutable audit log entry recording ticket creation, assignments,
    priority overrides, escalations, and SLA lifecycle transitions (ADR 0007).
    """

    __tablename__ = "ticket_events"
    __table_args__ = (
        Index("ix_ticket_events_ticket_id_created_at", "ticket_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("tickets.id", ondelete="RESTRICT"),
        nullable=False,
    )
    event_type: Mapped[str] = mapped_column(String(50), nullable=False)
    old_value: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    new_value: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    triggered_by: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        server_default=func.now(),
    )

    ticket: Mapped["Ticket"] = relationship("Ticket", back_populates="events")

    def __repr__(self) -> str:
        return f"<TicketEvent id={self.id} ticket_id={self.ticket_id} type={self.event_type!r}>"


class ModelEvaluation(Base):
    """Persisted ML model benchmark metrics for category and priority tasks."""

    __tablename__ = "model_evaluations"
    __table_args__ = (
        UniqueConstraint("task_name", "model_name", name="uq_model_evaluations_task_model"),
        CheckConstraint(
            "task_name IN ('category', 'priority')",
            name="valid_task_name",
        ),
        CheckConstraint("accuracy >= 0.0 AND accuracy <= 1.0", name="valid_accuracy"),
        CheckConstraint(
            "precision_macro >= 0.0 AND precision_macro <= 1.0",
            name="valid_precision_macro",
        ),
        CheckConstraint(
            "recall_macro >= 0.0 AND recall_macro <= 1.0",
            name="valid_recall_macro",
        ),
        CheckConstraint("f1_macro >= 0.0 AND f1_macro <= 1.0", name="valid_f1_macro"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_name: Mapped[str] = mapped_column(String(50), nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    precision_macro: Mapped[float] = mapped_column(Float, nullable=False)
    recall_macro: Mapped[float] = mapped_column(Float, nullable=False)
    f1_macro: Mapped[float] = mapped_column(Float, nullable=False)
    confusion_matrix: Mapped[Any] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=False,
    )
    is_best_model: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    trained_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        server_default=func.now(),
    )

    def __repr__(self) -> str:
        return (
            f"<ModelEvaluation id={self.id} task={self.task_name!r} "
            f"model={self.model_name!r} best={self.is_best_model}>"
        )
