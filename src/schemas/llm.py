"""
Simple SLA-Aware LLM Summarizer Schemas
Customer Support Intelligence Platform

Pydantic v2 request and response contracts for direct single-call LLM
summarization and suggested reply drafting (BRD FR-5, ADR 0004, no sentiment).
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class LLMSummarizeRequest(BaseModel):
    """Request payload for triggering or refreshing a ticket's SLA-aware LLM draft."""

    model_config = ConfigDict(extra="forbid")

    force_regenerate: bool = False


class LLMSummarizeResponse(BaseModel):
    """Response payload returning 2-sentence summary, SLA banner, action, and reply draft."""

    ticket_number: str
    summary: str
    urgency_banner: str
    suggested_action: str
    suggested_reply: str
    source: Literal["llm", "fallback", "cached"]
    sla_target_hours: int
    sla_deadline: datetime
    model_used: str
