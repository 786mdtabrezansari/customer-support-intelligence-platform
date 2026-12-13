"""
Simple SLA-Aware LLM Summarizer & Reply Drafter
Customer Support Intelligence Platform

Implements a direct, single-call LLM assistant aligned with BRD FR-5,
SAD Section 6, and ADR 0004 (no autonomous agents, no sentiment analysis,
no auto-sending):
- Primary SLA target uses Resolution SLA hours/deadline (CRITICAL=4h, HIGH=12h,
  MEDIUM=24h, LOW=48h), while Response SLA informs urgency and appears in
  the urgency banner.
- Supports direct OpenAI chat completions via httpx with automatic offline
  deterministic template fallback when unconfigured or on API failure.
- Supports DB-cached retrieval returning source="cached" and
  model_used="cached-draft" with live-recomputed urgency_banner and
  deterministic suggested_action.
"""

from datetime import datetime
import json
import logging
import re
from typing import Any, Optional, Union

import httpx
from sqlalchemy.orm import Session

from src.core.config import settings
from src.database.models import Ticket, TicketStatus
from src.database.repository import TicketRepository
from src.services.routing_service import (
    SLAStatus,
    TicketPriority,
    _ensure_utc,
    evaluate_sla_status,
    get_sla_durations,
)
from src.services.ticket_service import TicketNotFoundError

logger = logging.getLogger(__name__)

OPENAI_CHAT_COMPLETIONS_URL: str = "https://api.openai.com/v1/chat/completions"
TEMPLATE_FALLBACK_MODEL: str = "template-fallback"
CACHED_DRAFT_MODEL: str = "cached-draft"

_UNSET = object()

_CLOSED_STATUSES: frozenset[str] = frozenset(
    {TicketStatus.RESOLVED.value, TicketStatus.CLOSED.value}
)

_CATEGORY_ACTION_MAP: dict[str, str] = {
    "PAYMENT": (
        "Inspect payment gateway transaction logs, verify settlement status, "
        "and initiate reversal or reconciliation for any duplicate or failed charge."
    ),
    "REFUND": (
        "Validate refund eligibility against order and payment records, "
        "confirm payout status, and process or escalate the refund."
    ),
    "DELIVERY": (
        "Check carrier tracking and fulfillment warehouse status, "
        "confirm delivery ETA, or arrange a replacement shipment."
    ),
    "CANCELLATION": (
        "Verify current order fulfillment stage, cancel the order if eligible, "
        "and confirm any associated refund timeline."
    ),
    "ACCOUNT": (
        "Verify customer identity, audit recent account or access changes, "
        "and restore expected account permissions."
    ),
    "TECHNICAL": (
        "Reproduce the reported technical issue, inspect recent service logs, "
        "and coordinate a fix or verified workaround."
    ),
}

_CATEGORY_TEAM_MAP: dict[str, str] = {
    "PAYMENT": "Payments",
    "REFUND": "Payments & Refunds",
    "DELIVERY": "Logistics",
    "CANCELLATION": "Order Support",
    "ACCOUNT": "Account Support",
    "TECHNICAL": "Technical Support",
}

_FUTURE_HOURS_PROMISE_RE = re.compile(
    r"\bwithin\s+(?:the\s+next\s+)?(?P<hours>\d+)\s*(?:hour|hours|hr|hrs)\b",
    re.IGNORECASE,
)
_WORD_HOURS_PROMISE_RE = re.compile(
    r"\bwithin\s+(?:the\s+next\s+)?(?:an|one|two|three|four|twelve|twenty[- ]four|forty[- ]eight)\s+"
    r"(?:hour|hours|hr|hrs)\b",
    re.IGNORECASE,
)


def _format_duration_minutes(minutes: float) -> str:
    """Format a signed minute delta into a concise human-readable duration."""
    rounded = int(round(abs(minutes)))
    if rounded == 0:
        return "0m"
    hours, rem_mins = divmod(rounded, 60)
    if hours > 0 and rem_mins > 0:
        return f"{hours}h {rem_mins}m"
    if hours > 0:
        return f"{hours}h"
    return f"{rem_mins}m"


def _format_utc_iso(dt: Union[datetime, str]) -> str:
    """Format datetime or ISO string as canonical UTC timestamp ending in Z."""
    if isinstance(dt, str):
        cleaned = dt.strip()
        parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        return _ensure_utc(parsed).strftime("%Y-%m-%dT%H:%M:%SZ")
    return _ensure_utc(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_deadline_utc(dt: Union[datetime, str]) -> datetime:
    """Normalize a datetime or ISO string deadline into a UTC datetime."""
    if isinstance(dt, str):
        parsed = datetime.fromisoformat(dt.strip().replace("Z", "+00:00"))
        return _ensure_utc(parsed)
    return _ensure_utc(dt)


def _coerce_sla_status(value: Union[SLAStatus, str]) -> SLAStatus:
    """Convert an SLAStatus enum or string name into SLAStatus."""
    if isinstance(value, SLAStatus):
        return value
    return SLAStatus(str(value).strip().upper())


def _clean_inline(text: Optional[str], fallback: str = "") -> str:
    """Collapse excessive whitespace into single spaces."""
    if not isinstance(text, str):
        return fallback
    cleaned = re.sub(r"\s+", " ", text).strip()
    return cleaned if cleaned else fallback


def build_urgency_banner(
    *,
    priority: Union[TicketPriority, str],
    response_hours: int,
    resolution_hours: int,
    sla_resolution_deadline: Union[datetime, str],
    response_sla_status: Union[SLAStatus, str],
    resolution_sla_status: Union[SLAStatus, str],
    response_remaining_minutes: Optional[float] = None,
    resolution_remaining_minutes: Optional[float] = None,
    first_responded_at: Optional[datetime] = None,
    resolved_at: Optional[datetime] = None,
    requires_human_review: bool = False,
) -> str:
    """
    Build a concise operational banner displaying Resolution SLA (primary target),
    Response SLA (with unresponded urgency), deadline timestamp, and human-review flag.
    """
    prio_str = priority.value if isinstance(priority, TicketPriority) else str(priority).strip().upper()
    resp_status = _coerce_sla_status(response_sla_status)
    res_status = _coerce_sla_status(resolution_sla_status)
    deadline_iso = _format_utc_iso(sla_resolution_deadline)

    if first_responded_at is not None:
        resp_part = f"Response SLA: {response_hours}h [{resp_status.value}, frozen]"
    elif resp_status == SLAStatus.BREACHED:
        overdue = (
            f"{_format_duration_minutes(response_remaining_minutes)} overdue, "
            if response_remaining_minutes is not None
            else ""
        )
        resp_part = f"Response SLA: {response_hours}h [BREACHED - {overdue}first response pending]"
    elif resp_status == SLAStatus.APPROACHING_DEADLINE:
        left = (
            f"{_format_duration_minutes(response_remaining_minutes)} left, "
            if response_remaining_minutes is not None
            else ""
        )
        resp_part = f"Response SLA: {response_hours}h [APPROACHING - {left}first response urgent]"
    else:
        left = (
            f"{_format_duration_minutes(response_remaining_minutes)} left, "
            if response_remaining_minutes is not None
            else ""
        )
        resp_part = f"Response SLA: {response_hours}h [ON_TRACK - {left}awaiting first response]"

    if resolved_at is not None:
        res_part = (
            f"Resolution SLA: {resolution_hours}h "
            f"[{res_status.value}, resolved | Deadline: {deadline_iso}]"
        )
    elif res_status == SLAStatus.BREACHED:
        overdue = (
            f"{_format_duration_minutes(resolution_remaining_minutes)} overdue"
            if resolution_remaining_minutes is not None
            else "overdue"
        )
        res_part = (
            f"Resolution SLA: {resolution_hours}h "
            f"[BREACHED - {overdue} | Deadline: {deadline_iso}]"
        )
    elif res_status == SLAStatus.APPROACHING_DEADLINE:
        left = (
            f"{_format_duration_minutes(resolution_remaining_minutes)} left"
            if resolution_remaining_minutes is not None
            else "deadline near"
        )
        res_part = (
            f"Resolution SLA: {resolution_hours}h "
            f"[APPROACHING - {left} | Deadline: {deadline_iso}]"
        )
    else:
        left = (
            f"{_format_duration_minutes(resolution_remaining_minutes)} left"
            if resolution_remaining_minutes is not None
            else "on track"
        )
        res_part = (
            f"Resolution SLA: {resolution_hours}h "
            f"[ON_TRACK - {left} | Deadline: {deadline_iso}]"
        )

    banner = f"Priority: {prio_str} | {resp_part} | {res_part}"
    if requires_human_review:
        banner = f"{banner} | HUMAN REVIEW REQUIRED"
    return banner


def build_suggested_action(
    *,
    category: str,
    response_sla_status: Union[SLAStatus, str],
    resolution_sla_status: Union[SLAStatus, str],
    first_responded_at: Optional[datetime] = None,
    resolved_at: Optional[datetime] = None,
    requires_human_review: bool = False,
    ticket_status: str = TicketStatus.OPEN.value,
) -> str:
    """
    Build a deterministic operational action for support agents, incorporating
    human-review verification, unresponded urgency, and SLA status.
    """
    clean_cat = _clean_inline(category, "TECHNICAL").upper()
    clean_status = _clean_inline(ticket_status, TicketStatus.OPEN.value).upper()
    resp_status = _coerce_sla_status(response_sla_status)
    res_status = _coerce_sla_status(resolution_sla_status)

    base_action = _CATEGORY_ACTION_MAP.get(
        clean_cat,
        "Review customer details, verify category/priority assignment, and execute team runbook.",
    )

    directives: list[str] = []
    if requires_human_review:
        directives.append(
            "Human review required: verify ML category and priority prediction before proceeding."
        )

    if resolved_at is not None or clean_status in _CLOSED_STATUSES:
        directives.append(
            f"Ticket is {clean_status}; confirm resolution notes and keep audit record complete."
        )
        return " ".join(directives)

    if res_status == SLAStatus.BREACHED:
        directives.append(
            "Resolution SLA breached: escalate immediately and send direct customer status update."
        )
    elif res_status == SLAStatus.APPROACHING_DEADLINE:
        directives.append(
            "Resolution deadline approaching: prioritize immediate investigation and closure."
        )

    if first_responded_at is None:
        if resp_status == SLAStatus.BREACHED:
            directives.append(
                "First response overdue: send initial customer acknowledgment immediately."
            )
        elif resp_status == SLAStatus.APPROACHING_DEADLINE:
            directives.append(
                "First response urgent: send initial reply before Response SLA expires."
            )
        else:
            directives.append("Send initial customer reply within the Response SLA window.")

    directives.append(base_action)
    return " ".join(directives)


def _build_fallback_summary(
    *,
    subject: str,
    description: str,
    category: str,
    priority: str,
    ticket_status: str,
) -> str:
    """Generate a deterministic 2-sentence executive summary from ticket content."""
    clean_subj = _clean_inline(subject, "Support request").rstrip(".")
    clean_desc = _clean_inline(description, clean_subj)
    if len(clean_desc) > 180:
        clean_desc = clean_desc[:177].rsplit(" ", 1)[0].rstrip(".,;:") + "..."

    sentence_1 = (
        f"Customer reported a {category.lower()} issue regarding '{clean_subj}' "
        f"({priority} priority, status: {ticket_status})."
    )
    if not clean_desc.endswith((".", "!", "?")):
        clean_desc = f"{clean_desc}."
    sentence_2 = f"Reported details: {clean_desc}"
    return f"{sentence_1} {sentence_2}"


def _build_fallback_reply(
    *,
    customer_name: str,
    subject: str,
    category: str,
    sla_target_hours: int,
    sla_deadline: Union[datetime, str],
    response_hours: int,
    response_sla_status: Union[SLAStatus, str],
    resolution_sla_status: Union[SLAStatus, str],
    resolution_remaining_minutes: Optional[float] = None,
    first_responded_at: Optional[datetime] = None,
    resolved_at: Optional[datetime] = None,
    requires_human_review: bool = False,
    ticket_status: str = TicketStatus.OPEN.value,
) -> str:
    """
    Generate an empathetic, SLA-accurate draft reply that never promises an expired
    or misleading future SLA timeframe.
    """
    clean_name = _clean_inline(customer_name, "Customer")
    clean_subject = _clean_inline(subject, "your request")
    clean_cat = _clean_inline(category, "TECHNICAL").upper()
    clean_status = _clean_inline(ticket_status, TicketStatus.OPEN.value).upper()
    team_label = _CATEGORY_TEAM_MAP.get(clean_cat, "Support")
    deadline_iso = _format_utc_iso(sla_deadline)
    resp_status = _coerce_sla_status(response_sla_status)
    res_status = _coerce_sla_status(resolution_sla_status)

    review_note = (
        " A specialist is also reviewing your case details carefully to ensure accurate routing."
        if requires_human_review
        else ""
    )

    if resolved_at is not None or clean_status in _CLOSED_STATUSES:
        return (
            f"Dear {clean_name}, thank you for reaching out regarding '{clean_subject}'. "
            f"Our records show this ticket is marked {clean_status.lower()}; please let us know "
            f"if you need any additional follow-up from our {team_label} team."
        )

    if res_status == SLAStatus.BREACHED:
        return (
            f"Dear {clean_name}, please accept our sincere apologies for the delay on your request "
            f"regarding '{clean_subject}', which has exceeded our target resolution deadline "
            f"({deadline_iso}). Your ticket has been escalated for urgent priority handling by our "
            f"{team_label} team, and an agent is actively reviewing it to provide an immediate update."
            f"{review_note}"
        )

    if res_status == SLAStatus.APPROACHING_DEADLINE:
        remaining_clause = (
            f" (approximately {_format_duration_minutes(resolution_remaining_minutes)} remaining "
            f"before {deadline_iso})"
            if resolution_remaining_minutes is not None
            else f" (deadline: {deadline_iso})"
        )
        return (
            f"Dear {clean_name}, thank you for your patience regarding '{clean_subject}'. "
            f"Your request is approaching its resolution deadline{remaining_clause} and is receiving "
            f"prioritized attention from our {team_label} team so we can update you promptly."
            f"{review_note}"
        )

    if first_responded_at is None and resp_status == SLAStatus.BREACHED:
        return (
            f"Dear {clean_name}, we apologize for the delay in our initial response regarding "
            f"'{clean_subject}'. Our {team_label} team has prioritized your case and is actively "
            f"working toward resolution before {deadline_iso} (within our {sla_target_hours}-hour "
            f"resolution SLA window).{review_note}"
        )

    if first_responded_at is None:
        return (
            f"Dear {clean_name}, thank you for contacting us regarding '{clean_subject}'. "
            f"Our {team_label} team is prioritizing an initial response (Response SLA: "
            f"{response_hours} hours) and working toward full resolution within our "
            f"{sla_target_hours}-hour SLA target (deadline: {deadline_iso}).{review_note}"
        )

    return (
        f"Dear {clean_name}, thank you for following up regarding '{clean_subject}'. "
        f"Our {team_label} team is actively working on your case toward resolution within our "
        f"{sla_target_hours}-hour SLA target (deadline: {deadline_iso}).{review_note}"
    )


def _strip_json_fences(raw_content: str) -> str:
    """Strip optional markdown JSON code fences returned by chat models."""
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _guard_llm_output(
    *,
    raw_summary: Any,
    raw_action: Any,
    raw_reply: Any,
    fallback_reply: str,
    sla_target_hours: int,
    response_sla_status: SLAStatus,
    resolution_sla_status: SLAStatus,
    resolution_remaining_minutes: Optional[float],
    first_responded_at: Optional[datetime],
    resolved_at: Optional[datetime],
    requires_human_review: bool,
    ticket_status: str,
) -> Optional[dict[str, str]]:
    """
    Validate parsed LLM JSON fields and enforce SLA phrasing safety guards so
    breached, approaching, or resolved tickets never promise conflicting timeframes.
    """
    summary = _clean_inline(raw_summary if isinstance(raw_summary, str) else None)
    action = _clean_inline(raw_action if isinstance(raw_action, str) else None)
    reply = _clean_inline(raw_reply if isinstance(raw_reply, str) else None)
    if not summary or not action or not reply:
        return None

    if requires_human_review and "human review" not in action.lower():
        action = f"Human review required: {action}"

    def _promises_future_hours(text: str) -> Optional[int]:
        match = _FUTURE_HOURS_PROMISE_RE.search(text)
        if match:
            return int(match.group("hours"))
        if _WORD_HOURS_PROMISE_RE.search(text):
            return sla_target_hours
        return None

    promised_hours = _promises_future_hours(reply)
    is_closed = resolved_at is not None or ticket_status.upper() in _CLOSED_STATUSES

    if is_closed and promised_hours is not None:
        reply = fallback_reply
    elif resolution_sla_status == SLAStatus.BREACHED and promised_hours is not None:
        reply = fallback_reply
    elif resolution_sla_status == SLAStatus.APPROACHING_DEADLINE and promised_hours is not None:
        rem_mins = max(0.0, resolution_remaining_minutes or 0.0)
        if promised_hours * 60.0 > rem_mins:
            reply = fallback_reply
    elif (
        first_responded_at is None
        and response_sla_status == SLAStatus.BREACHED
        and re.search(r"\b(?:first|initial)\s+response\s+within\b", reply, re.IGNORECASE)
    ):
        reply = fallback_reply

    return {
        "summary": summary,
        "suggested_action": action,
        "suggested_reply": reply,
    }


def _build_llm_messages(
    *,
    customer_name: str,
    subject: str,
    description: str,
    category: str,
    priority: str,
    sla_target_hours: int,
    deadline_iso: str,
    response_hours: int,
    response_sla_status: SLAStatus,
    resolution_sla_status: SLAStatus,
    response_remaining_minutes: Optional[float],
    resolution_remaining_minutes: Optional[float],
    first_responded_at: Optional[datetime],
    resolved_at: Optional[datetime],
    requires_human_review: bool,
    ticket_status: str,
) -> list[dict[str, str]]:
    """Construct concise system and user prompts for direct JSON-mode summarization."""
    resp_state = (
        f"FROZEN ({response_sla_status.value})"
        if first_responded_at is not None
        else f"UNRESPONDED ({response_sla_status.value}, delta={response_remaining_minutes}m)"
    )
    res_state = (
        f"RESOLVED ({resolution_sla_status.value})"
        if resolved_at is not None
        else f"{resolution_sla_status.value} (delta={resolution_remaining_minutes}m)"
    )

    sla_rule = (
        "If Resolution SLA is BREACHED, apologize for the delay past the deadline, note urgent escalation, "
        "and NEVER promise a generic future window like 'within X hours'. "
        "If APPROACHING_DEADLINE, reflect the tight remaining time honestly without promising the full "
        f"{sla_target_hours}h window. "
        "If RESOLVED/CLOSED, summarize the closed/resolved state without promising future SLA timelines. "
        "If ON_TRACK and unresponded, acknowledge prompt first-response handling alongside the resolution deadline."
    )

    system_msg = (
        "You are a concise, SLA-aware customer support co-pilot. "
        "Return strict JSON only with exactly three string keys: "
        "'summary', 'suggested_action', 'suggested_reply'. "
        "Do NOT include sentiment fields. Never auto-promise expired SLA timeframes."
    )
    user_msg = (
        f"Ticket Context:\n"
        f"- Customer Name: {customer_name}\n"
        f"- Category: {category}\n"
        f"- Effective Priority: {priority}\n"
        f"- Ticket Status: {ticket_status}\n"
        f"- Human Review Required: {requires_human_review}\n"
        f"- Resolution SLA Target (Primary): {sla_target_hours} hours (Deadline: {deadline_iso}, State: {res_state})\n"
        f"- Response SLA Target: {response_hours} hours (State: {resp_state})\n\n"
        f"Customer Inbound Message:\n"
        f"Subject: {subject}\n"
        f"Description: {description}\n\n"
        f"Instructions:\n"
        f"1. 'summary': Exactly 2 concise sentences summarizing the issue.\n"
        f"2. 'suggested_action': Clear operational next step for the support agent"
        f"{' (start with Human review required: ...)' if requires_human_review else ''}.\n"
        f"3. 'suggested_reply': Polite, professional draft addressed to {customer_name}. {sla_rule}"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


class LLMService:
    """
    Single-call SLA-aware LLM summarizer and reply drafter with offline fallback
    and DB cache support (source='llm' | 'fallback' | 'cached').
    """

    def __init__(
        self,
        *,
        api_key: Any = _UNSET,
        model: Any = _UNSET,
        timeout: Any = _UNSET,
        approaching_sla_ratio: Any = _UNSET,
        base_url: str = OPENAI_CHAT_COMPLETIONS_URL,
        http_client: Optional[httpx.Client] = None,
    ):
        self._api_key_override = api_key
        self._model_override = model
        self._timeout_override = timeout
        self._approaching_sla_ratio_override = approaching_sla_ratio
        self.base_url = base_url
        self._http_client = http_client
        self.tickets = TicketRepository()

    @property
    def api_key(self) -> Optional[str]:
        if self._api_key_override is not _UNSET:
            val = self._api_key_override
            if isinstance(val, str):
                cleaned = val.strip()
                return cleaned if cleaned else None
            return val
        return settings.OPENAI_API_KEY

    @property
    def model(self) -> str:
        if self._model_override is not _UNSET:
            return str(self._model_override).strip()
        return settings.OPENAI_MODEL

    @property
    def timeout(self) -> float:
        if self._timeout_override is not _UNSET:
            return float(self._timeout_override)
        return float(settings.API_TIMEOUT)

    @property
    def approaching_sla_ratio(self) -> float:
        if self._approaching_sla_ratio_override is not _UNSET:
            return float(self._approaching_sla_ratio_override)
        return float(settings.APPROACHING_SLA_RATIO)

    def _post_openai_chat(
        self,
        messages: list[dict[str, str]],
        api_key: str,
        model_name: str,
    ) -> Optional[dict[str, Any]]:
        """Execute a single OpenAI Chat Completions request via httpx."""
        payload = {
            "model": model_name,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if self._http_client is not None:
            response = self._http_client.post(
                self.base_url,
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
        else:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    self.base_url,
                    json=payload,
                    headers=headers,
                )

        response.raise_for_status()
        body = response.json()
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("OpenAI response contained no choices.")
        content = choices[0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("OpenAI response message content was empty.")
        parsed = json.loads(_strip_json_fences(content))
        if not isinstance(parsed, dict):
            raise ValueError("OpenAI JSON payload was not an object.")
        return parsed

    def _get_ticket_or_raise(
        self,
        db: Session,
        ticket_identifier: Union[int, str],
    ) -> Ticket:
        """Fetch ticket by numeric primary key or CS-XXXXX tracking number."""
        ticket: Optional[Ticket] = None
        if isinstance(ticket_identifier, int) and not isinstance(ticket_identifier, bool):
            ticket = self.tickets.get_by_id(db, ticket_identifier, include_relations=True)
        elif isinstance(ticket_identifier, str) and ticket_identifier.strip():
            cleaned = ticket_identifier.strip()
            if cleaned.isdigit():
                ticket = self.tickets.get_by_id(db, int(cleaned), include_relations=True)
            else:
                ticket = self.tickets.get_by_ticket_number(db, cleaned, include_relations=True)
        else:
            raise TicketNotFoundError(f"Invalid ticket identifier: {ticket_identifier!r}.")

        if ticket is None:
            raise TicketNotFoundError(f"Ticket not found: {ticket_identifier!r}.")
        return ticket

    def generate_draft(
        self,
        *,
        customer_name: str,
        subject: str,
        description: str,
        category: str,
        priority: Union[TicketPriority, str],
        sla_target_hours: int,
        sla_deadline: Union[datetime, str],
        response_hours: Optional[int] = None,
        response_sla_status: Union[SLAStatus, str] = SLAStatus.ON_TRACK,
        resolution_sla_status: Union[SLAStatus, str] = SLAStatus.ON_TRACK,
        response_remaining_minutes: Optional[float] = None,
        resolution_remaining_minutes: Optional[float] = None,
        first_responded_at: Optional[datetime] = None,
        resolved_at: Optional[datetime] = None,
        requires_human_review: bool = False,
        ticket_status: str = TicketStatus.OPEN.value,
    ) -> dict[str, Any]:
        """
        Generate a 2-sentence summary, urgency_banner, suggested_action, and
        SLA-accurate suggested_reply via OpenAI or deterministic template fallback.
        """
        prio_str = (
            priority.value
            if isinstance(priority, TicketPriority)
            else str(priority).strip().upper()
        )
        durations = get_sla_durations(TicketPriority(prio_str))
        eff_res_hours = int(sla_target_hours or durations["resolution_hours"])
        eff_resp_hours = int(response_hours if response_hours is not None else durations["response_hours"])
        deadline_utc = _parse_deadline_utc(sla_deadline)
        deadline_iso = _format_utc_iso(deadline_utc)
        resp_status = _coerce_sla_status(response_sla_status)
        res_status = _coerce_sla_status(resolution_sla_status)
        clean_cat = _clean_inline(category, "TECHNICAL").upper()
        clean_status = _clean_inline(ticket_status, TicketStatus.OPEN.value).upper()

        urgency_banner = build_urgency_banner(
            priority=prio_str,
            response_hours=eff_resp_hours,
            resolution_hours=eff_res_hours,
            sla_resolution_deadline=deadline_utc,
            response_sla_status=resp_status,
            resolution_sla_status=res_status,
            response_remaining_minutes=response_remaining_minutes,
            resolution_remaining_minutes=resolution_remaining_minutes,
            first_responded_at=first_responded_at,
            resolved_at=resolved_at,
            requires_human_review=requires_human_review,
        )

        fallback_summary = _build_fallback_summary(
            subject=subject,
            description=description,
            category=clean_cat,
            priority=prio_str,
            ticket_status=clean_status,
        )
        fallback_action = build_suggested_action(
            category=clean_cat,
            response_sla_status=resp_status,
            resolution_sla_status=res_status,
            first_responded_at=first_responded_at,
            resolved_at=resolved_at,
            requires_human_review=requires_human_review,
            ticket_status=clean_status,
        )
        fallback_reply = _build_fallback_reply(
            customer_name=customer_name,
            subject=subject,
            category=clean_cat,
            sla_target_hours=eff_res_hours,
            sla_deadline=deadline_utc,
            response_hours=eff_resp_hours,
            response_sla_status=resp_status,
            resolution_sla_status=res_status,
            resolution_remaining_minutes=resolution_remaining_minutes,
            first_responded_at=first_responded_at,
            resolved_at=resolved_at,
            requires_human_review=requires_human_review,
            ticket_status=clean_status,
        )

        configured_key = self.api_key
        configured_model = self.model
        if configured_key:
            messages = _build_llm_messages(
                customer_name=_clean_inline(customer_name, "Customer"),
                subject=_clean_inline(subject, "Support request"),
                description=_clean_inline(description, subject),
                category=clean_cat,
                priority=prio_str,
                sla_target_hours=eff_res_hours,
                deadline_iso=deadline_iso,
                response_hours=eff_resp_hours,
                response_sla_status=resp_status,
                resolution_sla_status=res_status,
                response_remaining_minutes=response_remaining_minutes,
                resolution_remaining_minutes=resolution_remaining_minutes,
                first_responded_at=first_responded_at,
                resolved_at=resolved_at,
                requires_human_review=requires_human_review,
                ticket_status=clean_status,
            )
            try:
                parsed = self._post_openai_chat(messages, configured_key, configured_model)
                if parsed is not None:
                    guarded = _guard_llm_output(
                        raw_summary=parsed.get("summary"),
                        raw_action=parsed.get("suggested_action"),
                        raw_reply=parsed.get("suggested_reply"),
                        fallback_reply=fallback_reply,
                        sla_target_hours=eff_res_hours,
                        response_sla_status=resp_status,
                        resolution_sla_status=res_status,
                        resolution_remaining_minutes=resolution_remaining_minutes,
                        first_responded_at=first_responded_at,
                        resolved_at=resolved_at,
                        requires_human_review=requires_human_review,
                        ticket_status=clean_status,
                    )
                    if guarded is not None:
                        return {
                            "summary": guarded["summary"],
                            "urgency_banner": urgency_banner,
                            "suggested_action": guarded["suggested_action"],
                            "suggested_reply": guarded["suggested_reply"],
                            "source": "llm",
                            "sla_target_hours": eff_res_hours,
                            "sla_deadline": deadline_utc,
                            "model_used": configured_model,
                        }
                logger.warning("OpenAI returned invalid payload structure; using template fallback.")
            except Exception as exc:
                logger.warning(
                    "OpenAI chat completion failed (%s); using deterministic template fallback.",
                    exc.__class__.__name__,
                )

        return {
            "summary": fallback_summary,
            "urgency_banner": urgency_banner,
            "suggested_action": fallback_action,
            "suggested_reply": fallback_reply,
            "source": "fallback",
            "sla_target_hours": eff_res_hours,
            "sla_deadline": deadline_utc,
            "model_used": TEMPLATE_FALLBACK_MODEL,
        }

    def summarize_ticket(
        self,
        db: Session,
        ticket_identifier: Union[int, str],
        *,
        force_regenerate: bool = False,
        now: Optional[datetime] = None,
        commit: bool = True,
    ) -> dict[str, Any]:
        """
        Return an SLA-aware summary, urgency_banner, suggested_action, and
        suggested_reply for a persisted ticket.

        - Cache hit (force_regenerate=False with saved llm_summary & suggested_response):
          returns source="cached", model_used="cached-draft", recomputing urgency_banner
          and suggested_action live from current ticket/SLA state without calling OpenAI.
        - Cache miss or force_regenerate=True: generates fresh draft, persists
          llm_summary/suggested_response on the ticket, and returns source="llm" or "fallback".
        """
        action_utc = _ensure_utc(now)
        ticket = self._get_ticket_or_raise(db, ticket_identifier)

        durations = get_sla_durations(TicketPriority(ticket.priority))
        sla_eval = evaluate_sla_status(
            created_at=ticket.created_at,
            sla_response_deadline=ticket.sla_response_deadline,
            sla_resolution_deadline=ticket.sla_resolution_deadline,
            first_responded_at=ticket.first_responded_at,
            resolved_at=ticket.resolved_at,
            now=action_utc,
            approaching_threshold_ratio=self.approaching_sla_ratio,
        )
        sla_target_hours = durations["resolution_hours"]
        response_hours = durations["response_hours"]
        sla_deadline = _ensure_utc(ticket.sla_resolution_deadline)

        cached_summary = ticket.llm_summary
        cached_reply = ticket.suggested_response
        if (
            not force_regenerate
            and isinstance(cached_summary, str)
            and cached_summary.strip()
            and isinstance(cached_reply, str)
            and cached_reply.strip()
        ):
            urgency_banner = build_urgency_banner(
                priority=ticket.priority,
                response_hours=response_hours,
                resolution_hours=sla_target_hours,
                sla_resolution_deadline=sla_deadline,
                response_sla_status=sla_eval["response_sla_status"],
                resolution_sla_status=sla_eval["resolution_sla_status"],
                response_remaining_minutes=sla_eval["response_remaining_minutes"],
                resolution_remaining_minutes=sla_eval["resolution_remaining_minutes"],
                first_responded_at=ticket.first_responded_at,
                resolved_at=ticket.resolved_at,
                requires_human_review=bool(ticket.requires_human_review),
            )
            suggested_action = build_suggested_action(
                category=ticket.predicted_category,
                response_sla_status=sla_eval["response_sla_status"],
                resolution_sla_status=sla_eval["resolution_sla_status"],
                first_responded_at=ticket.first_responded_at,
                resolved_at=ticket.resolved_at,
                requires_human_review=bool(ticket.requires_human_review),
                ticket_status=ticket.status,
            )
            return {
                "ticket_number": ticket.ticket_number,
                "summary": cached_summary.strip(),
                "urgency_banner": urgency_banner,
                "suggested_action": suggested_action,
                "suggested_reply": cached_reply.strip(),
                "source": "cached",
                "sla_target_hours": sla_target_hours,
                "sla_deadline": sla_deadline,
                "model_used": CACHED_DRAFT_MODEL,
            }

        customer_name = ticket.customer.name if ticket.customer is not None else "Customer"
        draft = self.generate_draft(
            customer_name=customer_name,
            subject=ticket.subject,
            description=ticket.description,
            category=ticket.predicted_category,
            priority=ticket.priority,
            sla_target_hours=sla_target_hours,
            sla_deadline=sla_deadline,
            response_hours=response_hours,
            response_sla_status=sla_eval["response_sla_status"],
            resolution_sla_status=sla_eval["resolution_sla_status"],
            response_remaining_minutes=sla_eval["response_remaining_minutes"],
            resolution_remaining_minutes=sla_eval["resolution_remaining_minutes"],
            first_responded_at=ticket.first_responded_at,
            resolved_at=ticket.resolved_at,
            requires_human_review=bool(ticket.requires_human_review),
            ticket_status=ticket.status,
        )

        try:
            self.tickets.update_fields(
                db,
                ticket,
                llm_summary=draft["summary"],
                suggested_response=draft["suggested_reply"],
                updated_at=action_utc,
            )
            db.flush()
            if commit:
                db.commit()
        except Exception:
            if commit:
                db.rollback()
            raise

        return {
            "ticket_number": ticket.ticket_number,
            **draft,
        }


def generate_summary_and_reply(
    customer_name: str,
    subject: str,
    description: str,
    category: str,
    priority: Union[TicketPriority, str],
    sla_target_hours: int,
    sla_deadline: Union[datetime, str],
    *,
    response_hours: Optional[int] = None,
    response_sla_status: Union[SLAStatus, str] = SLAStatus.ON_TRACK,
    resolution_sla_status: Union[SLAStatus, str] = SLAStatus.ON_TRACK,
    response_remaining_minutes: Optional[float] = None,
    resolution_remaining_minutes: Optional[float] = None,
    first_responded_at: Optional[datetime] = None,
    resolved_at: Optional[datetime] = None,
    requires_human_review: bool = False,
    ticket_status: str = TicketStatus.OPEN.value,
    api_key: Any = _UNSET,
    model: Any = _UNSET,
    timeout: Any = _UNSET,
    http_client: Optional[httpx.Client] = None,
) -> dict[str, Any]:
    """
    Direct SLA-aware callable (SAD Section 6 without sentiment) generating
    summary, urgency_banner, suggested_action, and suggested_reply.
    """
    service = LLMService(
        api_key=api_key,
        model=model,
        timeout=timeout,
        http_client=http_client,
    )
    return service.generate_draft(
        customer_name=customer_name,
        subject=subject,
        description=description,
        category=category,
        priority=priority,
        sla_target_hours=sla_target_hours,
        sla_deadline=sla_deadline,
        response_hours=response_hours,
        response_sla_status=response_sla_status,
        resolution_sla_status=resolution_sla_status,
        response_remaining_minutes=response_remaining_minutes,
        resolution_remaining_minutes=resolution_remaining_minutes,
        first_responded_at=first_responded_at,
        resolved_at=resolved_at,
        requires_human_review=requires_human_review,
        ticket_status=ticket_status,
    )


def get_llm_service() -> LLMService:
    """Return a configured LLMService instance."""
    return LLMService()
