"""Operational Analytics Summary Endpoint."""

from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from src.api.auth import STAFF_ROLES, ActorContext, require_roles
from src.api.dependencies import get_ticket_service_dep
from src.api.exceptions import RESPONSES_STAFF_READ
from src.database.session import get_db
from src.schemas.ticket import TicketAnalyticsResponse
from src.services.ticket_service import TicketService

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/summary", response_model=TicketAnalyticsResponse, responses=RESPONSES_STAFF_READ)
def get_analytics_summary(
    db: Session = Depends(get_db),
    _actor: ActorContext = Depends(require_roles(*STAFF_ROLES)),
    ticket_service: TicketService = Depends(get_ticket_service_dep),
) -> dict[str, Any]:
    """Return real-time operational counters, live SLA breakdown, and MTTR metrics."""
    return ticket_service.get_analytics_summary(db)
