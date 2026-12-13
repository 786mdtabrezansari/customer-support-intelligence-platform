"""
API Authentication & Role-Based Access Control (RBAC)
Customer Support Intelligence Platform

Implements server-enforced interim API-key authentication (AGENT_API_KEY and
SUPERVISOR_API_KEY) behind an ActorContext + require_roles() dependency seam
aligned with ADR 0005 for seamless future JWT + bcrypt replacement.
"""

from dataclasses import dataclass
import hmac
from typing import Callable, Optional

from fastapi import Depends, Security
from fastapi.security import APIKeyHeader

from src.api.dependencies import get_app_settings
from src.api.exceptions import AuthenticationError, AuthorizationError
from src.core.config import Settings

ROLE_CUSTOMER: str = "CUSTOMER"
ROLE_AGENT: str = "AGENT"
ROLE_SUPERVISOR: str = "SUPERVISOR"
STAFF_ROLES: tuple[str, ...] = (ROLE_AGENT, ROLE_SUPERVISOR)

_api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description=(
        "Interim server-enforced API key authentication (AGENT_API_KEY or "
        "SUPERVISOR_API_KEY). JWT-ready seam aligned with ADR 0005."
    ),
)


@dataclass(frozen=True)
class ActorContext:
    """Verified server-derived caller identity and role for RBAC and audit trails."""

    role: str
    actor_id: str
    auth_scheme: str = "api_key"


def _constant_time_match(provided: str, configured: Optional[str]) -> bool:
    """Compare a supplied credential against a configured secret in constant time."""
    if not configured:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), configured.encode("utf-8"))


def resolve_actor_from_api_key(
    api_key: Optional[str],
    app_settings: Settings,
) -> Optional[ActorContext]:
    """
    Validate an X-API-Key header against configured server secrets.
    Returns None when no key header was provided; raises AuthenticationError if a
    non-empty key fails validation or server keys are unconfigured.
    """
    if api_key is None or not api_key.strip():
        return None

    cleaned = api_key.strip()
    if _constant_time_match(cleaned, app_settings.SUPERVISOR_API_KEY):
        return ActorContext(
            role=ROLE_SUPERVISOR,
            actor_id=ROLE_SUPERVISOR,
            auth_scheme="api_key",
        )
    if _constant_time_match(cleaned, app_settings.AGENT_API_KEY):
        return ActorContext(
            role=ROLE_AGENT,
            actor_id=ROLE_AGENT,
            auth_scheme="api_key",
        )
    raise AuthenticationError("Invalid API key.")


def get_optional_actor(
    api_key: Optional[str] = Security(_api_key_header),
    app_settings: Settings = Depends(get_app_settings),
) -> Optional[ActorContext]:
    """
    Resolve an optional staff ActorContext from X-API-Key.
    Public callers omitting the header receive None; invalid keys still fail 401.
    """
    return resolve_actor_from_api_key(api_key, app_settings)


def get_current_actor(
    actor: Optional[ActorContext] = Depends(get_optional_actor),
) -> ActorContext:
    """Require a valid authenticated staff ActorContext (HTTP 401 otherwise)."""
    if actor is None:
        raise AuthenticationError("Missing or invalid X-API-Key header.")
    return actor


def require_roles(*allowed_roles: str) -> Callable[[ActorContext], ActorContext]:
    """
    Declarative FastAPI role guard matching ADR 0005.
    Raises AuthorizationError (HTTP 403) when the verified actor's role is disallowed.
    """

    def _role_checker(actor: ActorContext = Depends(get_current_actor)) -> ActorContext:
        if actor.role not in allowed_roles:
            raise AuthorizationError(
                f"Role '{actor.role}' is not authorized to perform this operation."
            )
        return actor

    return _role_checker
