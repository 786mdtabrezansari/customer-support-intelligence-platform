"""SLA-Aware LLM Summarizer & Reply Drafter Endpoint."""

from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from src.api.auth import STAFF_ROLES, ActorContext, require_roles
from src.api.dependencies import get_llm_service_dep
from src.api.exceptions import RESPONSES_STAFF_TICKET_READ
from src.database.session import get_db
from src.schemas.llm import LLMSummarizeRequest, LLMSummarizeResponse
from src.services.llm_service import LLMService

router = APIRouter(tags=["LLM Assistant"])


@router.post(
    "/tickets/{ticket_identifier}/summarize",
    response_model=LLMSummarizeResponse,
    responses=RESPONSES_STAFF_TICKET_READ,
)
def summarize_ticket(
    ticket_identifier: str,
    payload: LLMSummarizeRequest,
    db: Session = Depends(get_db),
    _actor: ActorContext = Depends(require_roles(*STAFF_ROLES)),
    llm_service: LLMService = Depends(get_llm_service_dep),
) -> dict[str, Any]:
    """
    Generate or return cached 2-sentence SLA-aware summary, urgency banner,
    suggested agent action, and draft reply (human-in-the-loop, never auto-sent).
    """
    return llm_service.summarize_ticket(
        db,
        ticket_identifier,
        force_regenerate=payload.force_regenerate,
        commit=False,
    )
