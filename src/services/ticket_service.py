"""
Ticket Service Module
Customer Support Intelligence Platform

Central business-logic orchestrator unifying:
- ML prediction & confidence-gated routing (PredictionService / RoutingService)
- ACID multi-table persistence & immutable event logging (Repositories / ADR 0007)
- Ticket lifecycle state machine (BRD Section 4.2 & FR-4.3)
- Dual O(1) Response & Resolution SLA evaluation with Option A freeze protection
"""

from datetime import datetime
import hmac
from typing import Any, Optional, Union

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.core.config import settings
from src.database.models import (
    MessageSenderType,
    Ticket,
    TicketEventType,
    TicketStatus,
)
from src.database.repository import (
    CustomerRepository,
    TicketEventRepository,
    TicketMessageRepository,
    TicketRepository,
)
from src.services.prediction_service import PredictionService, get_prediction_service
from src.services.routing_service import (
    TicketPriority,
    _ensure_utc,
    calculate_sla_deadlines,
    evaluate_sla_status,
    validate_priority_override,
)


class TicketNotFoundError(LookupError):
    """Raised when a requested ticket ID or ticket_number does not exist."""


class InvalidStateTransitionError(ValueError):
    """Raised when an operation violates ticket lifecycle or frozen SLA rules."""


_ACTIVE_STATES: frozenset[str] = frozenset(
    {
        TicketStatus.OPEN.value,
        TicketStatus.ASSIGNED.value,
        TicketStatus.IN_PROGRESS.value,
        TicketStatus.ESCALATED.value,
    }
)


class TicketService:
    """
    Coordinates ticket intake, ML triage, validated lifecycle actions,
    immutable audit events, and dynamic O(1) dual-SLA monitoring.
    """

    def __init__(
        self,
        prediction_service: Optional[PredictionService] = None,
        confidence_threshold: Optional[float] = None,
        approaching_sla_ratio: Optional[float] = None,
    ):
        self.prediction_service = (
            prediction_service if prediction_service is not None else get_prediction_service()
        )
        self.confidence_threshold = (
            settings.CONFIDENCE_THRESHOLD
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        self.approaching_sla_ratio = (
            settings.APPROACHING_SLA_RATIO
            if approaching_sla_ratio is None
            else float(approaching_sla_ratio)
        )
        self.customers = CustomerRepository()
        self.tickets = TicketRepository()
        self.messages = TicketMessageRepository()
        self.events = TicketEventRepository()

    def _get_ticket_or_raise(
        self,
        db: Session,
        ticket_identifier: Union[int, str],
        include_relations: bool = False,
    ) -> Ticket:
        """Fetch ticket by integer primary key or CS-XXXXX tracking number."""
        ticket: Optional[Ticket] = None
        if isinstance(ticket_identifier, int) and not isinstance(ticket_identifier, bool):
            ticket = self.tickets.get_by_id(
                db, ticket_identifier, include_relations=include_relations
            )
        elif isinstance(ticket_identifier, str) and ticket_identifier.strip():
            cleaned = ticket_identifier.strip()
            if cleaned.isdigit():
                ticket = self.tickets.get_by_id(
                    db, int(cleaned), include_relations=include_relations
                )
            else:
                ticket = self.tickets.get_by_ticket_number(
                    db, cleaned, include_relations=include_relations
                )
        else:
            raise TicketNotFoundError(f"Invalid ticket identifier: {ticket_identifier!r}.")

        if ticket is None:
            raise TicketNotFoundError(f"Ticket not found: {ticket_identifier!r}.")
        return ticket

    def _evaluate_ticket_sla(
        self,
        ticket: Ticket,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """Compute live O(1) Response and Resolution SLA metrics for a Ticket row."""
        return evaluate_sla_status(
            created_at=ticket.created_at,
            sla_response_deadline=ticket.sla_response_deadline,
            sla_resolution_deadline=ticket.sla_resolution_deadline,
            first_responded_at=ticket.first_responded_at,
            resolved_at=ticket.resolved_at,
            now=now,
            approaching_threshold_ratio=self.approaching_sla_ratio,
        )

    def _serialize_ticket(
        self,
        ticket: Ticket,
        *,
        include_relations: bool = False,
        now: Optional[datetime] = None,
        inference_latency_ms: Optional[float] = None,
    ) -> dict[str, Any]:
        """Convert Ticket ORM instance + live O(1) SLA evaluation to a structured dict."""
        sla_eval = self._evaluate_ticket_sla(ticket, now=now)
        payload: dict[str, Any] = {
            "id": ticket.id,
            "ticket_number": ticket.ticket_number,
            "customer_id": ticket.customer_id,
            "customer": (
                {
                    "id": ticket.customer.id,
                    "name": ticket.customer.name,
                    "email": ticket.customer.email,
                    "phone": ticket.customer.phone,
                }
                if ticket.customer is not None
                else None
            ),
            "subject": ticket.subject,
            "description": ticket.description,
            "channel": ticket.channel,
            "predicted_category": ticket.predicted_category,
            "predicted_priority": ticket.predicted_priority,
            "priority": ticket.priority,
            "priority_override": ticket.priority_override,
            "department": ticket.department,
            "category_confidence": ticket.category_confidence,
            "priority_confidence": ticket.priority_confidence,
            "requires_human_review": ticket.requires_human_review,
            "status": ticket.status,
            "assigned_to": ticket.assigned_to,
            "sla_response_deadline": _ensure_utc(ticket.sla_response_deadline),
            "sla_resolution_deadline": _ensure_utc(ticket.sla_resolution_deadline),
            "first_responded_at": (
                _ensure_utc(ticket.first_responded_at)
                if ticket.first_responded_at is not None
                else None
            ),
            "resolved_at": (
                _ensure_utc(ticket.resolved_at) if ticket.resolved_at is not None else None
            ),
            "sla_status": sla_eval["sla_status"].value,
            "response_sla_status": sla_eval["response_sla_status"].value,
            "response_sla_breached": sla_eval["response_sla_breached"],
            "response_elapsed_ratio": sla_eval["response_elapsed_ratio"],
            "response_remaining_minutes": sla_eval["response_remaining_minutes"],
            "response_sla_frozen": sla_eval["response_sla_frozen"],
            "resolution_sla_status": sla_eval["resolution_sla_status"].value,
            "resolution_sla_breached": sla_eval["resolution_sla_breached"],
            "resolution_elapsed_ratio": sla_eval["resolution_elapsed_ratio"],
            "resolution_remaining_minutes": sla_eval["resolution_remaining_minutes"],
            "resolution_sla_frozen": sla_eval["resolution_sla_frozen"],
            "llm_summary": ticket.llm_summary,
            "suggested_response": ticket.suggested_response,
            "created_at": _ensure_utc(ticket.created_at),
            "updated_at": _ensure_utc(ticket.updated_at),
        }
        if inference_latency_ms is not None:
            payload["inference_latency_ms"] = inference_latency_ms
        if include_relations:
            payload["messages"] = [
                {
                    "id": msg.id,
                    "sender_type": msg.sender_type,
                    "message_body": msg.message_body,
                    "created_at": _ensure_utc(msg.created_at),
                }
                for msg in ticket.messages
            ]
            payload["events"] = [
                {
                    "id": ev.id,
                    "event_type": ev.event_type,
                    "old_value": ev.old_value,
                    "new_value": ev.new_value,
                    "triggered_by": ev.triggered_by,
                    "notes": ev.notes,
                    "created_at": _ensure_utc(ev.created_at),
                }
                for ev in ticket.events
            ]
        return payload

    def _finalize_and_serialize(
        self,
        db: Session,
        ticket: Ticket,
        *,
        commit: bool,
        now: datetime,
        inference_latency_ms: Optional[float] = None,
    ) -> dict[str, Any]:
        """Flush/commit transaction, refresh relationship collections, and serialize."""
        db.flush()
        if commit:
            db.commit()
        db.expire(ticket, ["messages", "events"])
        loaded = self.tickets.get_by_id(db, ticket.id, include_relations=True)
        assert loaded is not None
        return self._serialize_ticket(
            loaded,
            include_relations=True,
            now=now,
            inference_latency_ms=inference_latency_ms,
        )

    def _compute_override_deadlines(
        self,
        ticket: Ticket,
        new_priority: TicketPriority,
        action_utc: datetime,
    ) -> tuple[datetime, datetime, dict[str, Any]]:
        """
        Recalculate SLA deadlines on priority override using Option A (zero schema change),
        strictly preserving already-frozen Response SLA statuses and historical breaches.
        """
        created_utc = _ensure_utc(ticket.created_at)
        old_resp_dl = _ensure_utc(ticket.sla_response_deadline)
        old_eval = self._evaluate_ticket_sla(ticket, now=action_utc)

        new_deadlines = calculate_sla_deadlines(priority=new_priority, created_at=created_utc)
        new_resp_dl = new_deadlines["sla_response_deadline"]
        new_res_dl = new_deadlines["sla_resolution_deadline"]

        if ticket.first_responded_at is not None:
            first_resp_utc = _ensure_utc(ticket.first_responded_at)
            if new_res_dl >= old_resp_dl:
                # Response deadline stays locked at old_resp_dl so frozen status cannot change.
                final_resp_dl = old_resp_dl
            else:
                # Rare upgrade where new resolution deadline < old response deadline:
                # Option A narrows response deadline ONLY if frozen Response SLA outcome is identical.
                probe_eval = evaluate_sla_status(
                    created_at=created_utc,
                    sla_response_deadline=new_resp_dl,
                    sla_resolution_deadline=new_res_dl,
                    first_responded_at=first_resp_utc,
                    resolved_at=ticket.resolved_at,
                    now=action_utc,
                    approaching_threshold_ratio=self.approaching_sla_ratio,
                )
                if (
                    probe_eval["response_sla_status"] != old_eval["response_sla_status"]
                    or probe_eval["response_sla_breached"] != old_eval["response_sla_breached"]
                ):
                    raise InvalidStateTransitionError(
                        "Cannot override priority after first response when narrowing the response "
                        "deadline would alter the already-frozen Response SLA status or breach history."
                    )
                final_resp_dl = new_resp_dl
        else:
            # Active Response SLA: preserve historical breach if already past old_resp_dl.
            if old_eval["response_sla_breached"] and new_resp_dl > old_resp_dl:
                final_resp_dl = old_resp_dl
            else:
                final_resp_dl = new_resp_dl

        final_eval = evaluate_sla_status(
            created_at=created_utc,
            sla_response_deadline=final_resp_dl,
            sla_resolution_deadline=new_res_dl,
            first_responded_at=ticket.first_responded_at,
            resolved_at=ticket.resolved_at,
            now=action_utc,
            approaching_threshold_ratio=self.approaching_sla_ratio,
        )
        return final_resp_dl, new_res_dl, final_eval

    def create_ticket(
        self,
        db: Session,
        *,
        customer_name: str,
        customer_email: str,
        subject: str,
        description: str,
        channel: str = "WEB",
        customer_phone: Optional[str] = None,
        priority_override: Optional[Union[str, TicketPriority]] = None,
        created_at: Optional[datetime] = None,
        triggered_by: str = "SYSTEM",
        commit: bool = True,
    ) -> dict[str, Any]:
        """
        Run ML classification + confidence-gated routing, then persist Customer,
        Ticket (CS-XXXXX), initial CUSTOMER message, and TICKET_CREATED audit event
        atomically inside one transaction.
        """
        created_utc = _ensure_utc(created_at)
        validated_override = validate_priority_override(priority_override)

        # Fail fast on invalid text before creating any DB state.
        triage = self.prediction_service.predict_and_route(
            subject=subject,
            description=description,
            priority_override=validated_override,
            created_at=created_utc,
        )

        try:
            customer, _ = self.customers.get_or_create(
                db,
                name=customer_name,
                email=customer_email,
                phone=customer_phone,
            )

            ticket = self.tickets.create(
                db,
                customer_id=customer.id,
                subject=subject,
                description=description,
                channel=channel,
                predicted_category=str(triage["predicted_category"]),
                predicted_priority=str(triage["predicted_priority"]),
                priority=triage["priority"].value,
                priority_override=(
                    validated_override.value if validated_override is not None else None
                ),
                department=triage["department"].value,
                category_confidence=float(triage["category_confidence"]),
                priority_confidence=float(triage["priority_confidence"]),
                requires_human_review=bool(triage["requires_human_review"]),
                status=TicketStatus.OPEN.value,
                sla_status=triage["sla_status"].value,
                response_sla_status=triage["response_sla_status"].value,
                resolution_sla_status=triage["resolution_sla_status"].value,
                sla_response_deadline=triage["sla_response_deadline"],
                sla_resolution_deadline=triage["sla_resolution_deadline"],
            )
            if created_at is not None:
                ticket.created_at = created_utc
                ticket.updated_at = created_utc
                db.flush()

            self.messages.add_message(
                db,
                ticket_id=ticket.id,
                sender_type=MessageSenderType.CUSTOMER.value,
                message_body=description,
            )

            self.events.add_event(
                db,
                ticket_id=ticket.id,
                event_type=TicketEventType.TICKET_CREATED.value,
                old_value=None,
                new_value=TicketStatus.OPEN.value,
                triggered_by=triggered_by,
                notes=(
                    f"ML category={ticket.predicted_category} ({ticket.category_confidence:.4f}), "
                    f"predicted_priority={ticket.predicted_priority} ({ticket.priority_confidence:.4f}), "
                    f"department={ticket.department}, human_review={ticket.requires_human_review}."
                ),
            )
            if validated_override is not None:
                self.events.add_event(
                    db,
                    ticket_id=ticket.id,
                    event_type=TicketEventType.PRIORITY_OVERRIDE.value,
                    old_value=ticket.predicted_priority,
                    new_value=validated_override.value,
                    triggered_by=triggered_by,
                    notes="Supervisor priority override applied on ticket creation.",
                )

            return self._finalize_and_serialize(
                db,
                ticket,
                commit=commit,
                now=created_utc,
                inference_latency_ms=float(triage["latency_ms"]),
            )
        except Exception:
            if commit:
                db.rollback()
            raise

    def get_ticket(
        self,
        db: Session,
        ticket_identifier: Union[int, str],
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """Fetch a single ticket with messages, audit events, and live O(1) SLA timers."""
        ticket = self._get_ticket_or_raise(db, ticket_identifier, include_relations=True)
        return self._serialize_ticket(ticket, include_relations=True, now=now)

    def get_customer_ticket_status(
        self,
        db: Session,
        *,
        ticket_number: str,
        customer_email: str,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """
        Verify ticket ownership via CS-XXXXX tracking number + normalized customer_email
        (constant-time comparison) and return strictly sanitized customer-safe fields.

        Security Note: Raises identical TicketNotFoundError for missing tickets and
        mismatched emails to prevent ticket-number enumeration. Intended as interim
        knowledge-based lookup until full ADR 0005 customer JWT auth is implemented.
        """
        clean_number = ticket_number.strip().upper() if isinstance(ticket_number, str) else ""
        clean_email = customer_email.strip().lower() if isinstance(customer_email, str) else ""

        ticket = (
            self.tickets.get_by_ticket_number(db, clean_number, include_relations=True)
            if clean_number.startswith("CS-")
            else None
        )
        stored_email = (
            ticket.customer.email.strip().lower()
            if ticket is not None and ticket.customer is not None and ticket.customer.email
            else ""
        )
        email_matches = bool(clean_email) and bool(stored_email) and hmac.compare_digest(
            clean_email.encode("utf-8"),
            stored_email.encode("utf-8"),
        )
        if ticket is None or not email_matches:
            raise TicketNotFoundError("Ticket not found or email does not match.")

        sla_eval = self._evaluate_ticket_sla(ticket, now=now)
        allowed_senders = {MessageSenderType.CUSTOMER.value, MessageSenderType.AGENT.value}
        return {
            "ticket_number": ticket.ticket_number,
            "subject": ticket.subject,
            "channel": ticket.channel,
            "status": ticket.status,
            "priority": ticket.priority,
            "department": ticket.department,
            "sla_status": sla_eval["sla_status"].value,
            "sla_response_deadline": _ensure_utc(ticket.sla_response_deadline),
            "sla_resolution_deadline": _ensure_utc(ticket.sla_resolution_deadline),
            "first_responded_at": (
                _ensure_utc(ticket.first_responded_at)
                if ticket.first_responded_at is not None
                else None
            ),
            "resolved_at": (
                _ensure_utc(ticket.resolved_at) if ticket.resolved_at is not None else None
            ),
            "created_at": _ensure_utc(ticket.created_at),
            "updated_at": _ensure_utc(ticket.updated_at),
            "messages": [
                {
                    "id": msg.id,
                    "sender_type": msg.sender_type,
                    "message_body": msg.message_body,
                    "created_at": _ensure_utc(msg.created_at),
                }
                for msg in ticket.messages
                if msg.sender_type in allowed_senders
            ],
        }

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
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """List filtered, SLA-ordered tickets enriched with real-time SLA evaluations."""
        items, total = self.tickets.list_tickets(
            db,
            status=status,
            priority=priority,
            department=department,
            sla_status=sla_status,
            requires_human_review=requires_human_review,
            customer_id=customer_id,
            assigned_to=assigned_to,
            search=search,
            limit=limit,
            offset=offset,
        )
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": [self._serialize_ticket(item, include_relations=False, now=now) for item in items],
        }

    def assign_ticket(
        self,
        db: Session,
        ticket_identifier: Union[int, str],
        agent_name: str,
        *,
        triggered_by: str = "SUPERVISOR",
        notes: Optional[str] = None,
        now: Optional[datetime] = None,
        commit: bool = True,
    ) -> dict[str, Any]:
        """Assign an active ticket to an agent and log an immutable audit event."""
        if not isinstance(agent_name, str) or not agent_name.strip():
            raise ValueError("agent_name must be a non-empty string.")
        clean_agent = agent_name.strip()
        action_utc = _ensure_utc(now)

        try:
            ticket = self._get_ticket_or_raise(db, ticket_identifier, include_relations=True)
            if ticket.status not in _ACTIVE_STATES:
                raise InvalidStateTransitionError(
                    f"Cannot assign ticket {ticket.ticket_number} in status '{ticket.status}'."
                )

            old_assignee = ticket.assigned_to
            old_status = ticket.status
            new_status = (
                TicketStatus.ASSIGNED.value
                if old_status == TicketStatus.OPEN.value
                else old_status
            )

            self.tickets.update_fields(
                db,
                ticket,
                assigned_to=clean_agent,
                status=new_status,
                updated_at=action_utc,
            )
            self.events.add_event(
                db,
                ticket_id=ticket.id,
                event_type=TicketEventType.TICKET_ASSIGNED.value,
                old_value=old_assignee,
                new_value=clean_agent,
                triggered_by=triggered_by,
                notes=notes or f"Assigned to {clean_agent} (status: {old_status} -> {new_status}).",
            )
            if new_status != old_status:
                self.events.add_event(
                    db,
                    ticket_id=ticket.id,
                    event_type=TicketEventType.STATUS_CHANGE.value,
                    old_value=old_status,
                    new_value=new_status,
                    triggered_by=triggered_by,
                    notes=f"Status updated on assignment to {clean_agent}.",
                )

            return self._finalize_and_serialize(db, ticket, commit=commit, now=action_utc)
        except Exception:
            if commit:
                db.rollback()
            raise

    def post_agent_reply(
        self,
        db: Session,
        ticket_identifier: Union[int, str],
        message_body: str,
        *,
        agent_name: Optional[str] = None,
        reply_at: Optional[datetime] = None,
        commit: bool = True,
    ) -> dict[str, Any]:
        """
        Record an AGENT reply on an active ticket. Disallowed on RESOLVED/CLOSED.
        Locks first_responded_at on the first reply, freezing Response SLA permanently.
        """
        if not isinstance(message_body, str) or not message_body.strip():
            raise ValueError("Agent reply message_body must be a non-empty string.")
        reply_utc = _ensure_utc(reply_at)

        try:
            ticket = self._get_ticket_or_raise(db, ticket_identifier, include_relations=True)
            if ticket.status not in _ACTIVE_STATES:
                raise InvalidStateTransitionError(
                    f"Cannot post agent reply to ticket {ticket.ticket_number} "
                    f"in status '{ticket.status}'."
                )

            old_status = ticket.status
            new_status = (
                TicketStatus.IN_PROGRESS.value
                if old_status in {TicketStatus.OPEN.value, TicketStatus.ASSIGNED.value}
                else old_status
            )

            updates: dict[str, Any] = {
                "status": new_status,
                "updated_at": reply_utc,
            }
            if isinstance(agent_name, str) and agent_name.strip():
                updates["assigned_to"] = agent_name.strip()

            is_first_response = ticket.first_responded_at is None
            if is_first_response:
                if reply_utc < _ensure_utc(ticket.created_at):
                    raise ValueError("reply_at cannot be earlier than ticket created_at.")
                updates["first_responded_at"] = reply_utc

            self.tickets.update_fields(db, ticket, **updates)

            sla_eval = self._evaluate_ticket_sla(ticket, now=reply_utc)
            self.tickets.update_fields(
                db,
                ticket,
                sla_status=sla_eval["sla_status"].value,
                response_sla_status=sla_eval["response_sla_status"].value,
                resolution_sla_status=sla_eval["resolution_sla_status"].value,
            )

            self.messages.add_message(
                db,
                ticket_id=ticket.id,
                sender_type=MessageSenderType.AGENT.value,
                message_body=message_body.strip(),
            )
            actor = (
                agent_name.strip()
                if isinstance(agent_name, str) and agent_name.strip()
                else (ticket.assigned_to or "AGENT")
            )
            self.events.add_event(
                db,
                ticket_id=ticket.id,
                event_type=TicketEventType.AGENT_REPLY.value,
                old_value=old_status,
                new_value=new_status,
                triggered_by=actor,
                notes=(
                    "First agent reply recorded; Response SLA frozen as "
                    f"{sla_eval['response_sla_status'].value}."
                    if is_first_response
                    else "Follow-up agent reply recorded."
                ),
            )

            return self._finalize_and_serialize(db, ticket, commit=commit, now=reply_utc)
        except Exception:
            if commit:
                db.rollback()
            raise

    def override_priority(
        self,
        db: Session,
        ticket_identifier: Union[int, str],
        new_priority: Union[str, TicketPriority],
        *,
        triggered_by: str = "SUPERVISOR",
        reason: Optional[str] = None,
        now: Optional[datetime] = None,
        commit: bool = True,
    ) -> dict[str, Any]:
        """
        Apply a supervisor priority override on an unresolved ticket, recalculating
        active SLA deadlines while preserving frozen Response SLA & historical breaches.
        """
        validated_priority = validate_priority_override(new_priority)
        if validated_priority is None:
            raise ValueError("new_priority cannot be None for override_priority().")
        action_utc = _ensure_utc(now)

        try:
            ticket = self._get_ticket_or_raise(db, ticket_identifier, include_relations=True)
            if ticket.status not in _ACTIVE_STATES:
                raise InvalidStateTransitionError(
                    f"Cannot override priority for ticket {ticket.ticket_number} "
                    f"in status '{ticket.status}'."
                )

            old_priority = ticket.priority
            resp_dl, res_dl, final_eval = self._compute_override_deadlines(
                ticket, validated_priority, action_utc
            )

            self.tickets.update_fields(
                db,
                ticket,
                priority=validated_priority.value,
                priority_override=validated_priority.value,
                sla_response_deadline=resp_dl,
                sla_resolution_deadline=res_dl,
                sla_status=final_eval["sla_status"].value,
                response_sla_status=final_eval["response_sla_status"].value,
                resolution_sla_status=final_eval["resolution_sla_status"].value,
                updated_at=action_utc,
            )

            self.events.add_event(
                db,
                ticket_id=ticket.id,
                event_type=TicketEventType.PRIORITY_OVERRIDE.value,
                old_value=old_priority,
                new_value=validated_priority.value,
                triggered_by=triggered_by,
                notes=reason or f"Priority overridden from {old_priority} to {validated_priority.value}.",
            )

            return self._finalize_and_serialize(db, ticket, commit=commit, now=action_utc)
        except Exception:
            if commit:
                db.rollback()
            raise

    def escalate_ticket(
        self,
        db: Session,
        ticket_identifier: Union[int, str],
        reason: str,
        *,
        new_priority: Optional[Union[str, TicketPriority]] = None,
        triggered_by: str = "AGENT",
        now: Optional[datetime] = None,
        commit: bool = True,
    ) -> dict[str, Any]:
        """Escalate an active ticket (and optionally raise priority with SLA freeze safety)."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Escalation reason must be a non-empty string.")
        validated_priority = validate_priority_override(new_priority)
        action_utc = _ensure_utc(now)

        try:
            ticket = self._get_ticket_or_raise(db, ticket_identifier, include_relations=True)
            if ticket.status not in _ACTIVE_STATES:
                raise InvalidStateTransitionError(
                    f"Cannot escalate ticket {ticket.ticket_number} in status '{ticket.status}'."
                )

            old_status = ticket.status
            old_priority = ticket.priority

            updates: dict[str, Any] = {
                "status": TicketStatus.ESCALATED.value,
                "updated_at": action_utc,
            }

            if validated_priority is not None and validated_priority.value != old_priority:
                resp_dl, res_dl, final_eval = self._compute_override_deadlines(
                    ticket, validated_priority, action_utc
                )
                updates.update(
                    {
                        "priority": validated_priority.value,
                        "priority_override": validated_priority.value,
                        "sla_response_deadline": resp_dl,
                        "sla_resolution_deadline": res_dl,
                        "sla_status": final_eval["sla_status"].value,
                        "response_sla_status": final_eval["response_sla_status"].value,
                        "resolution_sla_status": final_eval["resolution_sla_status"].value,
                    }
                )

            self.tickets.update_fields(db, ticket, **updates)

            self.events.add_event(
                db,
                ticket_id=ticket.id,
                event_type=TicketEventType.ESCALATED.value,
                old_value=old_status,
                new_value=TicketStatus.ESCALATED.value,
                triggered_by=triggered_by,
                notes=reason.strip(),
            )
            if validated_priority is not None and validated_priority.value != old_priority:
                self.events.add_event(
                    db,
                    ticket_id=ticket.id,
                    event_type=TicketEventType.PRIORITY_OVERRIDE.value,
                    old_value=old_priority,
                    new_value=validated_priority.value,
                    triggered_by=triggered_by,
                    notes=f"Priority updated during escalation: {reason.strip()}",
                )

            return self._finalize_and_serialize(db, ticket, commit=commit, now=action_utc)
        except Exception:
            if commit:
                db.rollback()
            raise

    def resolve_ticket(
        self,
        db: Session,
        ticket_identifier: Union[int, str],
        *,
        resolution_note: Optional[str] = None,
        triggered_by: str = "AGENT",
        resolved_at: Optional[datetime] = None,
        commit: bool = True,
    ) -> dict[str, Any]:
        """Resolve an active ticket, permanently locking resolved_at and freezing Resolution SLA."""
        resolved_utc = _ensure_utc(resolved_at)

        try:
            ticket = self._get_ticket_or_raise(db, ticket_identifier, include_relations=True)
            if ticket.status not in _ACTIVE_STATES:
                raise InvalidStateTransitionError(
                    f"Cannot resolve ticket {ticket.ticket_number} in status '{ticket.status}'."
                )

            created_utc = _ensure_utc(ticket.created_at)
            if resolved_utc < created_utc:
                raise ValueError("resolved_at cannot be earlier than ticket created_at.")

            old_status = ticket.status
            self.tickets.update_fields(
                db,
                ticket,
                status=TicketStatus.RESOLVED.value,
                resolved_at=resolved_utc,
                updated_at=resolved_utc,
            )

            final_eval = self._evaluate_ticket_sla(ticket, now=resolved_utc)
            self.tickets.update_fields(
                db,
                ticket,
                sla_status=final_eval["sla_status"].value,
                response_sla_status=final_eval["response_sla_status"].value,
                resolution_sla_status=final_eval["resolution_sla_status"].value,
            )

            self.events.add_event(
                db,
                ticket_id=ticket.id,
                event_type=TicketEventType.RESOLVED.value,
                old_value=old_status,
                new_value=TicketStatus.RESOLVED.value,
                triggered_by=triggered_by,
                notes=(
                    resolution_note.strip()
                    if isinstance(resolution_note, str) and resolution_note.strip()
                    else f"Resolved; Resolution SLA frozen as {final_eval['resolution_sla_status'].value}."
                ),
            )

            return self._finalize_and_serialize(db, ticket, commit=commit, now=resolved_utc)
        except Exception:
            if commit:
                db.rollback()
            raise

    def close_ticket(
        self,
        db: Session,
        ticket_identifier: Union[int, str],
        *,
        notes: Optional[str] = None,
        triggered_by: str = "AGENT",
        now: Optional[datetime] = None,
        commit: bool = True,
    ) -> dict[str, Any]:
        """Close a RESOLVED ticket per BRD Section 4.2 state machine."""
        action_utc = _ensure_utc(now)

        try:
            ticket = self._get_ticket_or_raise(db, ticket_identifier, include_relations=True)
            if ticket.status != TicketStatus.RESOLVED.value:
                raise InvalidStateTransitionError(
                    f"Only RESOLVED tickets can be closed; ticket {ticket.ticket_number} "
                    f"is '{ticket.status}'."
                )

            self.tickets.update_fields(
                db,
                ticket,
                status=TicketStatus.CLOSED.value,
                updated_at=action_utc,
            )
            self.events.add_event(
                db,
                ticket_id=ticket.id,
                event_type=TicketEventType.CLOSED.value,
                old_value=TicketStatus.RESOLVED.value,
                new_value=TicketStatus.CLOSED.value,
                triggered_by=triggered_by,
                notes=(
                    notes.strip()
                    if isinstance(notes, str) and notes.strip()
                    else "Ticket confirmed and closed."
                ),
            )

            return self._finalize_and_serialize(db, ticket, commit=commit, now=action_utc)
        except Exception:
            if commit:
                db.rollback()
            raise

    def get_analytics_summary(
        self,
        db: Session,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """
        Compute operational metrics: total/open/high-critical counts,
        live dynamic SLA breakdown, category/priority/department distributions,
        and Mean Time to Resolution (overall, by category, and by department).
        """
        counts = self.tickets.get_summary_counts(db)
        ref_utc = _ensure_utc(now)

        def _normalize_group_key(raw_value: Optional[str]) -> str:
            if isinstance(raw_value, str):
                cleaned = raw_value.strip().upper()
                if cleaned:
                    return cleaned
            return "UNKNOWN"

        def _compute_grouped_mttr(grouped: dict[str, list[float]]) -> dict[str, float]:
            return {
                key: round(sum(values) / len(values), 2)
                for key, values in sorted(grouped.items())
                if values
            }

        all_tickets = db.scalars(select(Ticket)).all()
        live_sla_counts = {"ON_TRACK": 0, "APPROACHING_DEADLINE": 0, "BREACHED": 0}
        open_count = 0
        high_critical_open = 0
        resolution_hours_list: list[float] = []
        category_resolution_hours: dict[str, list[float]] = {}
        department_resolution_hours: dict[str, list[float]] = {}

        for ticket in all_tickets:
            sla_eval = self._evaluate_ticket_sla(ticket, now=ref_utc)
            live_sla_counts[sla_eval["sla_status"].value] += 1

            if ticket.status in _ACTIVE_STATES:
                open_count += 1
                if ticket.priority in {"CRITICAL", "HIGH"}:
                    high_critical_open += 1

            if ticket.resolved_at is not None and ticket.created_at is not None:
                delta_sec = (
                    _ensure_utc(ticket.resolved_at) - _ensure_utc(ticket.created_at)
                ).total_seconds()
                res_hours = max(0.0, delta_sec / 3600.0)
                resolution_hours_list.append(res_hours)

                cat_key = _normalize_group_key(ticket.predicted_category)
                dept_key = _normalize_group_key(ticket.department)
                category_resolution_hours.setdefault(cat_key, []).append(res_hours)
                department_resolution_hours.setdefault(dept_key, []).append(res_hours)

        mttr_hours = (
            round(sum(resolution_hours_list) / len(resolution_hours_list), 2)
            if resolution_hours_list
            else None
        )

        return {
            "total_tickets": counts["total"],
            "open_tickets": open_count,
            "high_critical_open": high_critical_open,
            "live_sla_counts": live_sla_counts,
            "by_status": counts["by_status"],
            "by_priority": counts["by_priority"],
            "by_department": counts["by_department"],
            "by_category": counts["by_category"],
            "mttr_hours": mttr_hours,
            "mttr_by_category": _compute_grouped_mttr(category_resolution_hours),
            "mttr_by_department": _compute_grouped_mttr(department_resolution_hours),
        }
