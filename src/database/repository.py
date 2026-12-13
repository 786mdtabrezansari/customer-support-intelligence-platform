"""
Database Repository Module
Customer Support Intelligence Platform

Encapsulates pure SQLAlchemy 2.0 data-access operations (ADR 0002 & ADR 0007):
- CustomerRepository (case-insensitive email lookup, savepoint-safe get_or_create)
- TicketRepository (ID-based CS-XXXXX generation, filtered queue, summary counts)
- TicketMessageRepository (ordered conversation messages)
- TicketEventRepository (append-only immutable audit log)
- ModelEvaluationRepository (read-only ML benchmark queries)

Design Rules:
- Repositories call db.flush(), NEVER db.commit(), leaving ACID transaction
  boundaries to the calling service or get_db() session provider.
- No delete methods exist on Customer, Ticket, TicketMessage, or TicketEvent,
  reinforcing database-level ondelete="RESTRICT" audit protection.
- Business transition rules, ML inference, and SLA calculations remain strictly
  decoupled inside TicketService, PredictionService, and RoutingService.
"""

from typing import Any, Optional
from uuid import uuid4

from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload, selectinload

from src.database.models import (
    Customer,
    ModelEvaluation,
    Ticket,
    TicketEvent,
    TicketMessage,
)

_IMMUTABLE_TICKET_FIELDS: frozenset[str] = frozenset(
    {"id", "ticket_number", "customer_id", "created_at"}
)
_MAX_PAGE_LIMIT: int = 200


def _normalize_email(email: str) -> str:
    """Validate and normalize customer email to stripped lowercase."""
    if not isinstance(email, str) or not email.strip():
        raise ValueError("Customer email must be a non-empty string.")
    return email.strip().lower()


def _require_non_empty(value: str, field_name: str) -> str:
    """Validate that a required string field is non-empty after stripping."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


class CustomerRepository:
    """Data-access operations for Customer entities."""

    def get_by_id(self, db: Session, customer_id: int) -> Optional[Customer]:
        """Fetch a customer by integer primary key."""
        return db.get(Customer, customer_id)

    def get_by_email(self, db: Session, email: str) -> Optional[Customer]:
        """Fetch a customer by normalized email address."""
        normalized = _normalize_email(email)
        stmt = select(Customer).where(Customer.email == normalized)
        return db.scalar(stmt)

    def create(
        self,
        db: Session,
        name: str,
        email: str,
        phone: Optional[str] = None,
    ) -> Customer:
        """Create and flush a new Customer without committing the outer transaction."""
        clean_name = _require_non_empty(name, "Customer name")
        normalized_email = _normalize_email(email)
        clean_phone = phone.strip() if isinstance(phone, str) and phone.strip() else None

        customer = Customer(name=clean_name, email=normalized_email, phone=clean_phone)
        db.add(customer)
        db.flush()
        return customer

    def get_or_create(
        self,
        db: Session,
        name: str,
        email: str,
        phone: Optional[str] = None,
    ) -> tuple[Customer, bool]:
        """
        Fetch an existing customer by normalized email or create one safely using
        a SQL SAVEPOINT (db.begin_nested()) so concurrent duplicate-email inserts
        recover without rolling back the caller's outer transaction.

        Returns:
            (customer, created_flag)
        """
        clean_name = _require_non_empty(name, "Customer name")
        normalized_email = _normalize_email(email)
        clean_phone = phone.strip() if isinstance(phone, str) and phone.strip() else None

        existing = self.get_by_email(db, normalized_email)
        if existing is not None:
            return existing, False

        try:
            with db.begin_nested():
                customer = Customer(
                    name=clean_name,
                    email=normalized_email,
                    phone=clean_phone,
                )
                db.add(customer)
                db.flush()
            return customer, True
        except IntegrityError:
            # Recover if a concurrent transaction committed the same email first;
            # re-raise if IntegrityError came from any other constraint violation.
            existing_after_conflict = self.get_by_email(db, normalized_email)
            if existing_after_conflict is not None:
                return existing_after_conflict, False
            raise


class TicketRepository:
    """Data-access operations for Ticket entities and queue queries."""

    def create(
        self,
        db: Session,
        *,
        customer_id: int,
        subject: str,
        description: str,
        predicted_category: str,
        predicted_priority: str,
        priority: str,
        department: str,
        category_confidence: float,
        priority_confidence: float,
        requires_human_review: bool,
        sla_response_deadline: Any,
        sla_resolution_deadline: Any,
        channel: str = "WEB",
        priority_override: Optional[str] = None,
        status: str = "OPEN",
        assigned_to: Optional[str] = None,
        sla_status: str = "ON_TRACK",
        response_sla_status: str = "ON_TRACK",
        resolution_sla_status: str = "ON_TRACK",
        llm_summary: Optional[str] = None,
        suggested_response: Optional[str] = None,
    ) -> Ticket:
        """
        Persist a new Ticket and derive its unique CS-XXXXX ticket_number
        from the database-generated ID inside the active transaction.
        """
        clean_subject = _require_non_empty(subject, "Ticket subject")
        clean_description = _require_non_empty(description, "Ticket description")
        clean_channel = _require_non_empty(channel, "Ticket channel").upper()
        temp_number = f"TMP-{uuid4().hex[:24]}"

        ticket = Ticket(
            ticket_number=temp_number,
            customer_id=customer_id,
            subject=clean_subject,
            description=clean_description,
            channel=clean_channel,
            predicted_category=predicted_category,
            predicted_priority=predicted_priority,
            priority=priority,
            priority_override=priority_override,
            department=department,
            category_confidence=category_confidence,
            priority_confidence=priority_confidence,
            requires_human_review=requires_human_review,
            status=status,
            assigned_to=assigned_to,
            sla_status=sla_status,
            response_sla_status=response_sla_status,
            resolution_sla_status=resolution_sla_status,
            sla_response_deadline=sla_response_deadline,
            sla_resolution_deadline=sla_resolution_deadline,
            llm_summary=llm_summary,
            suggested_response=suggested_response,
        )
        db.add(ticket)
        db.flush()

        ticket.ticket_number = f"CS-{10000 + ticket.id}"
        db.flush()
        return ticket

    def get_by_id(
        self,
        db: Session,
        ticket_id: int,
        include_relations: bool = False,
    ) -> Optional[Ticket]:
        """Fetch a ticket by primary key, optionally eager-loading relations."""
        stmt = select(Ticket).where(Ticket.id == ticket_id)
        if include_relations:
            stmt = stmt.options(
                selectinload(Ticket.customer),
                selectinload(Ticket.messages),
                selectinload(Ticket.events),
            )
        return db.scalar(stmt)

    def get_by_ticket_number(
        self,
        db: Session,
        ticket_number: str,
        include_relations: bool = False,
    ) -> Optional[Ticket]:
        """Fetch a ticket by unique tracking number (e.g., CS-10001)."""
        normalized = _require_non_empty(ticket_number, "ticket_number").upper()
        stmt = select(Ticket).where(Ticket.ticket_number == normalized)
        if include_relations:
            stmt = stmt.options(
                selectinload(Ticket.customer),
                selectinload(Ticket.messages),
                selectinload(Ticket.events),
            )
        return db.scalar(stmt)

    def list_tickets(
        self,
        db: Session,
        *,
        status: Optional[str] = None,
        priority: Optional[str] = None,
        department: Optional[str] = None,
        sla_status: Optional[str] = None,
        requires_human_review: Optional[bool] = None,
        customer_id: Optional[int] = None,
        assigned_to: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Ticket], int]:
        """
        Query filtered tickets ordered by SLA urgency (resolution deadline ASC)
        with eager-loaded Customer and total count for pagination.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= _MAX_PAGE_LIMIT):
            raise ValueError(f"limit must be an integer between 1 and {_MAX_PAGE_LIMIT}, got {limit!r}.")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError(f"offset must be a non-negative integer, got {offset!r}.")

        filters: list[Any] = []
        if status is not None:
            filters.append(Ticket.status == status.strip().upper())
        if priority is not None:
            filters.append(Ticket.priority == priority.strip().upper())
        if department is not None:
            filters.append(Ticket.department == department.strip().upper())
        if sla_status is not None:
            filters.append(Ticket.sla_status == sla_status.strip().upper())
        if requires_human_review is not None:
            filters.append(Ticket.requires_human_review == bool(requires_human_review))
        if customer_id is not None:
            filters.append(Ticket.customer_id == customer_id)
        if assigned_to is not None:
            filters.append(Ticket.assigned_to == assigned_to.strip())
        if isinstance(search, str) and search.strip():
            pattern = f"%{search.strip()}%"
            filters.append(
                or_(
                    Ticket.ticket_number.ilike(pattern),
                    Ticket.subject.ilike(pattern),
                )
            )

        count_stmt = select(func.count(Ticket.id))
        if filters:
            count_stmt = count_stmt.where(*filters)
        total_count = int(db.scalar(count_stmt) or 0)

        data_stmt = select(Ticket).options(joinedload(Ticket.customer))
        if filters:
            data_stmt = data_stmt.where(*filters)
        data_stmt = (
            data_stmt.order_by(
                Ticket.sla_resolution_deadline.asc(),
                Ticket.created_at.asc(),
                Ticket.id.asc(),
            )
            .limit(limit)
            .offset(offset)
        )
        items = list(db.scalars(data_stmt).unique().all())
        return items, total_count

    def update_fields(self, db: Session, ticket: Ticket, **fields: Any) -> Ticket:
        """
        Mechanically update mutable attributes on a persisted Ticket and flush.
        Business transition validation is enforced upstream in TicketService.
        """
        for attr, value in fields.items():
            if attr in _IMMUTABLE_TICKET_FIELDS:
                raise ValueError(f"Field '{attr}' is immutable and cannot be updated.")
            if not hasattr(Ticket, attr):
                raise ValueError(f"Ticket has no attribute named '{attr}'.")
            setattr(ticket, attr, value)

        db.flush()
        return ticket

    def get_summary_counts(self, db: Session) -> dict[str, Any]:
        """Return lightweight SQL GROUP BY counts for operational analytics."""
        total = int(db.scalar(select(func.count(Ticket.id))) or 0)

        def _group_counts(column: Any) -> dict[str, int]:
            rows = db.execute(select(column, func.count(Ticket.id)).group_by(column)).all()
            return {str(key): int(cnt) for key, cnt in rows}

        return {
            "total": total,
            "by_status": _group_counts(Ticket.status),
            "by_priority": _group_counts(Ticket.priority),
            "by_department": _group_counts(Ticket.department),
            "by_category": _group_counts(Ticket.predicted_category),
            "by_sla_status": _group_counts(Ticket.sla_status),
        }


class TicketMessageRepository:
    """Data-access operations for ticket conversation messages."""

    def add_message(
        self,
        db: Session,
        ticket_id: int,
        sender_type: str,
        message_body: str,
    ) -> TicketMessage:
        """Append and flush a CUSTOMER or AGENT message on a ticket."""
        clean_sender = _require_non_empty(sender_type, "sender_type").upper()
        clean_body = _require_non_empty(message_body, "message_body")

        msg = TicketMessage(
            ticket_id=ticket_id,
            sender_type=clean_sender,
            message_body=clean_body,
        )
        db.add(msg)
        db.flush()
        return msg

    def list_by_ticket(self, db: Session, ticket_id: int) -> list[TicketMessage]:
        """Return chronological messages for a ticket."""
        stmt = (
            select(TicketMessage)
            .where(TicketMessage.ticket_id == ticket_id)
            .order_by(TicketMessage.created_at.asc(), TicketMessage.id.asc())
        )
        return list(db.scalars(stmt).all())


class TicketEventRepository:
    """Append-only data-access operations for immutable TicketEvent audit logs."""

    def add_event(
        self,
        db: Session,
        ticket_id: int,
        event_type: str,
        old_value: Optional[str] = None,
        new_value: Optional[str] = None,
        triggered_by: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> TicketEvent:
        """Append and flush an immutable TicketEvent entry."""
        clean_type = _require_non_empty(event_type, "event_type").upper()
        event = TicketEvent(
            ticket_id=ticket_id,
            event_type=clean_type,
            old_value=old_value,
            new_value=new_value,
            triggered_by=triggered_by,
            notes=notes,
        )
        db.add(event)
        db.flush()
        return event

    def list_by_ticket(self, db: Session, ticket_id: int) -> list[TicketEvent]:
        """Return chronological immutable audit events for a ticket."""
        stmt = (
            select(TicketEvent)
            .where(TicketEvent.ticket_id == ticket_id)
            .order_by(TicketEvent.created_at.asc(), TicketEvent.id.asc())
        )
        return list(db.scalars(stmt).all())


class ModelEvaluationRepository:
    """Read-only data-access queries for persisted ModelEvaluation benchmarks."""

    def list_all(
        self,
        db: Session,
        task_name: Optional[str] = None,
    ) -> list[ModelEvaluation]:
        """List stored benchmark evaluations, optionally filtered by task_name."""
        stmt = select(ModelEvaluation)
        if task_name is not None:
            stmt = stmt.where(ModelEvaluation.task_name == task_name.strip().lower())
        stmt = stmt.order_by(
            ModelEvaluation.task_name.asc(),
            ModelEvaluation.f1_macro.desc(),
            ModelEvaluation.model_name.asc(),
        )
        return list(db.scalars(stmt).all())

    def get_best_models(self, db: Session) -> dict[str, ModelEvaluation]:
        """Return the selected best model record keyed by task_name ('category', 'priority')."""
        stmt = select(ModelEvaluation).where(ModelEvaluation.is_best_model.is_(True))
        rows = db.scalars(stmt).all()
        return {row.task_name: row for row in rows}
