"""
Text Preprocessing Module
Customer Support Intelligence Platform

Provides deterministic, low-latency text cleaning and normalization shared
identically across offline ML training (Phase 3) and live FastAPI inference
(Phase 6) to prevent train-serving skew.
"""

import re
from typing import Optional

# Pre-compiled patterns for sub-millisecond inference latency (BRD NFR-1)
_ORDER_ID_RE = re.compile(r"\bord-\d+\b", re.IGNORECASE)
_TXN_ID_RE = re.compile(r"\btxn-\d+\b", re.IGNORECASE)
_CURRENCY_RE = re.compile(
    r"(?:₹|\$|€|£|\b(?:rs\.?|inr|usd)\s*)\d[\d,]*(?:\.\d+)?",
    re.IGNORECASE,
)
_PUNCT_RE = re.compile(r"[^\w\s]")
_WHITESPACE_RE = re.compile(r"\s+")

# Normalize common informal customer shorthand into canonical words
_SHORTHAND_PATTERNS = [
    (re.compile(r"\bpls\b", re.IGNORECASE), "please"),
    (re.compile(r"\bplz\b", re.IGNORECASE), "please"),
    (re.compile(r"\btxn\b", re.IGNORECASE), "transaction"),
    (re.compile(r"\bacct\b", re.IGNORECASE), "account"),
    (re.compile(r"\bcant\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bim\b", re.IGNORECASE), "i am"),
    (re.compile(r"\bmsg\b", re.IGNORECASE), "message"),
    (re.compile(r"\basap\b", re.IGNORECASE), "as soon as possible"),
]


def clean_text(text: Optional[str]) -> str:
    """
    Normalize a raw customer support string for TF-IDF feature extraction.

    Steps:
    1. Replace high-cardinality random IDs and currency figures with semantic
       underscore tokens (kept intact by TF-IDF's \\w+ tokenizer).
    2. Expand common informal shorthand before punctuation stripping.
    3. Lowercase, strip punctuation noise, and collapse whitespace.
    """
    if not text or not isinstance(text, str):
        return ""

    normalized = text.strip()
    if not normalized:
        return ""

    # Entity tokenization prevents memorizing unique order/transaction numbers
    normalized = _ORDER_ID_RE.sub(" order_id_token ", normalized)
    normalized = _TXN_ID_RE.sub(" txn_id_token ", normalized)
    normalized = _CURRENCY_RE.sub(" currency_amount ", normalized)

    for pattern, replacement in _SHORTHAND_PATTERNS:
        normalized = pattern.sub(replacement, normalized)

    normalized = normalized.lower()
    # Replace punctuation with spaces so adjacent words never merge accidentally
    normalized = _PUNCT_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def clean_ticket_text(subject: Optional[str], description: Optional[str]) -> str:
    """
    Combine and normalize a ticket's subject and description into a single
    model-ready text string.
    """
    combined = f"{subject or ''} {description or ''}".strip()
    return clean_text(combined)
