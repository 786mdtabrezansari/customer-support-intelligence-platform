"""Ticket Intake, Queue & Lifecycle REST Endpoints."""

from typing import Annotated, Any, Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from src.api.auth import (
    ROLE_CUSTOMER,
    ROLE_SUPERVISOR,
    STAFF_ROLES,
    ActorContext,
    get_optional_actor,
    require_roles,
)
from src.api.dependencies import (
    enforce_customer_status_rate_limit,
    get_ticket_service_dep,
)
from src.api.exceptions import (
    RESPONSES_CREATE_TICKET,
    RESPONSES_CUSTOMER_STATUS,
    RESPONSES_STAFF_READ,
    RESPONSES_STAFF_TICKET_MUTATION,
    RESPONSES_STAFF_TICKET_READ,
    RESPONSES_SUPERVISOR_TICKET_MUTATION,
    AuthorizationError,
)
from src.database.session import get_db
from src.schemas.ticket import (
    CustomerTicketStatusRequest,
    CustomerTicketStatusResponse,
    TicketAssignRequest,
    TicketCloseRequest,
    TicketCreateRequest,
    TicketDetailResponse,
    TicketEscalateRequest,
    TicketFilterParams,
    TicketListResponse,
    TicketPriorityOverrideRequest,
    TicketReplyRequest,
    TicketResolveRequest,
)
from src.services.ticket_service import TicketService

router = APIRouter(prefix="/tickets", tags=["Tickets"])


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=TicketDetailResponse,
    responses=RESPONSES_CREATE_TICKET,
)
def create_ticket(
    payload: TicketCreateRequest,
    db: Session = Depends(get_db),
    actor: Optional[ActorContext] = Depends(get_optional_actor),
    ticket_service: TicketService = Depends(get_ticket_service_dep),
) -> dict[str, Any]:
    """
    Ingest a customer support ticket, run ML classification + dual-SLA setup,
    and persist atomically. Public callers may omit priority_override; non-null
    priority_override requires verified Supervisor credentials (HTTP 403 otherwise).
    """
    if payload.priority_override is not None:
        if actor is None or actor.role != ROLE_SUPERVISOR:
            raise AuthorizationError(
                "Supervisor role is required to apply priority_override on ticket creation."
            )

    triggered_by = actor.actor_id if actor is not None else ROLE_CUSTOMER
    return ticket_service.create_ticket(
        db,
        customer_name=payload.customer_name,
        customer_email=payload.customer_email,
        subject=payload.subject,
        description=payload.description,
        channel=payload.channel,
        customer_phone=payload.customer_phone,
        priority_override=payload.priority_override,
        triggered_by=triggered_by,
        commit=False,
    )


@router.post(
    "/status",
    response_model=CustomerTicketStatusResponse,
    dependencies=[Depends(enforce_customer_status_rate_limit)],
    responses=RESPONSES_CUSTOMER_STATUS,
)
def lookup_customer_ticket_status(
    payload: CustomerTicketStatusRequest,
    db: Session = Depends(get_db),
    ticket_service: TicketService = Depends(get_ticket_service_dep),
) -> dict[str, Any]:
    """
    Public customer ticket status lookup requiring both CS-XXXXX tracking number
    and matching customer_email. Protected by an interim in-memory sliding-window
    rate limiter (HTTP 429) and uniform 404 anti-enumeration responses.
    """
    return ticket_service.get_customer_ticket_status(
        db,
        ticket_number=payload.ticket_number,
        customer_email=payload.customer_email,
    )


@router.get("", response_model=TicketListResponse, responses=RESPONSES_STAFF_READ)
def list_tickets(
    filters: Annotated[TicketFilterParams, Query()],
    db: Session = Depends(get_db),
    _actor: ActorContext = Depends(require_roles(*STAFF_ROLES)),
    ticket_service: TicketService = Depends(get_ticket_service_dep),
) -> dict[str, Any]:
    """List paginated tickets ordered by SLA urgency with live O(1) SLA timers."""
    return ticket_service.list_tickets(
        db,
        status=filters.status.value if filters.status is not None else None,
        priority=filters.priority.value if filters.priority is not None else None,
        department=filters.department.value if filters.department is not None else None,
        sla_status=filters.sla_status.value if filters.sla_status is not None else None,
        requires_human_review=filters.requires_human_review,
        customer_id=filters.customer_id,
        assigned_to=filters.assigned_to,
        search=filters.search,
        limit=filters.limit,
        offset=filters.offset,
    )


@router.get(
    "/{ticket_identifier}",
    response_model=TicketDetailResponse,
    responses=RESPONSES_STAFF_TICKET_READ,
)
def get_ticket_detail(
    ticket_identifier: str,
    db: Session = Depends(get_db),
    _actor: ActorContext = Depends(require_roles(*STAFF_ROLES)),
    ticket_service: TicketService = Depends(get_ticket_service_dep),
) -> dict[str, Any]:
    """Fetch complete ticket metadata, messages, immutable audit events, and live SLA metrics."""
    return ticket_service.get_ticket(db, ticket_identifier)


@router.post(
    "/{ticket_identifier}/assign",
    response_model=TicketDetailResponse,
    responses=RESPONSES_SUPERVISOR_TICKET_MUTATION,
)
def assign_ticket(
    ticket_identifier: str,
    payload: TicketAssignRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(require_roles(ROLE_SUPERVISOR)),
    ticket_service: TicketService = Depends(get_ticket_service_dep),
) -> dict[str, Any]:
    """Assign an active ticket to an operational agent (Supervisor only)."""
    return ticket_service.assign_ticket(
        db,
        ticket_identifier,
        payload.agent_name,
        triggered_by=actor.actor_id,
        notes=payload.notes,
        commit=False,
    )


@router.post(
    "/{ticket_identifier}/reply",
    response_model=TicketDetailResponse,
    responses=RESPONSES_STAFF_TICKET_MUTATION,
)
def post_agent_reply(
    ticket_identifier: str,
    payload: TicketReplyRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(require_roles(*STAFF_ROLES)),
    ticket_service: TicketService = Depends(get_ticket_service_dep),
) -> dict[str, Any]:
    """Record an agent reply and freeze Response SLA on first response."""
    return ticket_service.post_agent_reply(
        db,
        ticket_identifier,
        payload.message_body,
        agent_name=actor.actor_id,
        commit=False,
    )


@router.patch(
    "/{ticket_identifier}/priority",
    response_model=TicketDetailResponse,
    responses=RESPONSES_SUPERVISOR_TICKET_MUTATION,
)
def override_ticket_priority(
    ticket_identifier: str,
    payload: TicketPriorityOverrideRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(require_roles(ROLE_SUPERVISOR)),
    ticket_service: TicketService = Depends(get_ticket_service_dep),
) -> dict[str, Any]:
    """Apply a Supervisor-only priority override with SLA freeze preservation."""
    return ticket_service.override_priority(
        db,
        ticket_identifier,
        payload.new_priority,
        triggered_by=actor.actor_id,
        reason=payload.reason,
        commit=False,
    )


@router.post(
    "/{ticket_identifier}/escalate",
    response_model=TicketDetailResponse,
    responses=RESPONSES_STAFF_TICKET_MUTATION,
)
def escalate_ticket(
    ticket_identifier: str,
    payload: TicketEscalateRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(require_roles(*STAFF_ROLES)),
    ticket_service: TicketService = Depends(get_ticket_service_dep),
) -> dict[str, Any]:
    """Escalate an active ticket; optional new_priority requires Supervisor role."""
    if payload.new_priority is not None and actor.role != ROLE_SUPERVISOR:
        raise AuthorizationError(
            "Supervisor role is required to change priority during escalation."
        )
    return ticket_service.escalate_ticket(
        db,
        ticket_identifier,
        payload.reason,
        new_priority=payload.new_priority,
        triggered_by=actor.actor_id,
        commit=False,
    )


@router.post(
    "/{ticket_identifier}/resolve",
    response_model=TicketDetailResponse,
    responses=RESPONSES_STAFF_TICKET_MUTATION,
)
def resolve_ticket(
    ticket_identifier: str,
    payload: TicketResolveRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(require_roles(*STAFF_ROLES)),
    ticket_service: TicketService = Depends(get_ticket_service_dep),
) -> dict[str, Any]:
    """Resolve an active ticket, permanently locking Resolution SLA."""
    return ticket_service.resolve_ticket(
        db,
        ticket_identifier,
        resolution_note=payload.resolution_note,
        triggered_by=actor.actor_id,
        commit=False,
    )


@router.post(
    "/{ticket_identifier}/close",
    response_model=TicketDetailResponse,
    responses=RESPONSES_STAFF_TICKET_MUTATION,
)
def close_ticket(
    ticket_identifier: str,
    payload: TicketCloseRequest,
    db: Session = Depends(get_db),
    actor: ActorContext = Depends(require_roles(*STAFF_ROLES)),
    ticket_service: TicketService = Depends(get_ticket_service_dep),
) -> dict[str, Any]:
    """Close a RESOLVED ticket."""
    return ticket_service.close_ticket(
        db,
        ticket_identifier,
        notes=payload.notes,
        triggered_by=actor.actor_id,
        commit=False,
    )
