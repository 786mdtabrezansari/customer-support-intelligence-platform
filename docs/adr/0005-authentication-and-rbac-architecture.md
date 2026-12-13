# ADR 0005: Authentication & Role-Based Access Control (RBAC) Architecture

## Status

Status: **Accepted**

## Context

The platform must serve multiple classes of users with distinct permission boundaries:

- **CUSTOMERS:** Submitting inquiries, viewing their own ticket statuses and message threads.
- **AGENTS:** Claiming tickets, responding to customers, adding internal notes, resolving issues within their assigned department.
- **MANAGERS:** Overseeing queue health across all departments, reassigning tickets, reviewing SLA breach alerts, accessing executive analytics.
- **ADMINS:** Managing system configuration, user provisioning, SLA policy tuning, and ML model retraining.

The system requires an authentication mechanism that is stateless, standards-compliant, secure, and scalable across horizontally replicated API instances.

## Decision

We implement **Stateless JSON Web Token (JWT) Authentication using OAuth2 Password Bearer Flow** combined with **Declarative Role-Based Access Control (RBAC) via FastAPI Dependency Injection**.

### Rationale

1. **Stateless Scalability:** JWT tokens encode identity claims (`sub`, `email`, `role`, `department_id`) cryptographically signed with HMAC-SHA256 (`HS256`). API instances verify tokens locally using the shared secret without querying a central session database for every HTTP request.
2. **Standardized OAuth2 Bearer Tokens:** Complies with RFC 6750, enabling seamless integration with frontend web clients (Streamlit / React), native mobile apps, and automated API testing tools.
3. **Password Security via Passlib / Bcrypt:** User passwords are stored using salted `bcrypt` hashes with a computational work factor of 12, protecting against rainbow table and offline brute-force attacks.
4. **Declarative FastAPI Dependency Guards:** Authorization is enforced at the route level via reusable dependency callables:

   ```python
   def require_roles(*allowed_roles: str):
       def role_checker(current_user: User = Depends(get_current_active_user)):
           if current_user.role not in allowed_roles:
               raise HTTPException(
                   status_code=status.HTTP_403_FORBIDDEN,
                   detail="Insufficient operational permissions."
               )
           return current_user
       return role_checker
   ```

## Consequences

### Positive

- Zero database overhead for authenticating routine API read/write operations.
- Fine-grained route protection preventing privilege escalation.
- Clean separation between identity authentication and business logic execution.

### Negative

- Stateless tokens cannot be revoked immediately before their expiration without maintaining a Redis-backed token denylist (blocklist).
- Token payload size increases HTTP header size slightly compared to a compact session cookie.

## Mitigations

- Short access token lifespan (15–30 minutes) paired with a longer-lived refresh token (7 days).
- Critical administrative operations (e.g., changing passwords or deleting accounts) explicitly check the database user `is_active` flag.

## Implementation Alignment

- **Original Intent vs. Current Interim Auth:** Stateless **JWT + `bcrypt` (`CUSTOMERS`, `AGENTS`, `MANAGERS`, `ADMINS`) remains a future-target architectural design and is NOT currently active**. There is no `users` table, login endpoint, JWT issuer, or password hashing in the current codebase.
- **Active Authentication (`X-API-Key`):** Implemented in `src/api/auth.py` using `APIKeyHeader(name="X-API-Key")` validated in constant time via `hmac.compare_digest()` against configured `AGENT_API_KEY` and `SUPERVISOR_API_KEY` environment secrets (failing closed with `401 Unauthorized` when missing/invalid/unconfigured on staff endpoints).
- **Active Roles & Dependency Seam:**
  - Active staff roles: **`AGENT`** and **`SUPERVISOR`** (plus unauthenticated **`CUSTOMER`** intake and knowledge-based status lookup via `POST /api/v1/tickets/status`).
  - `ActorContext` (`role`, `actor_id`, `auth_scheme="api_key"`) and `require_roles(*allowed_roles)` in `src/api/auth.py` preserve the exact FastAPI dependency seam designed above so JWT + `bcrypt` can replace `resolve_actor_from_api_key()` later without changing route handlers or domain services.
- **Enforced RBAC Boundaries (`src/api/routes/tickets.py`):**
  - `SUPERVISOR` only (`403 Forbidden` for `AGENT`): `priority_override` on `POST /api/v1/tickets`, `POST /api/v1/tickets/{ticket_identifier}/assign`, `PATCH /api/v1/tickets/{ticket_identifier}/priority`, and `new_priority` on `POST /api/v1/tickets/{ticket_identifier}/escalate`.
  - `AGENT` or `SUPERVISOR`: queue/detail reads, `/reply`, `/escalate` (without `new_priority`), `/resolve`, `/close`, `/summarize`, `/ml/predict`, `/ml/benchmarks`, and `/analytics/summary`.
- **Streamlit UI Auth Alignment:** Staff sign-in in `src/ui/components/sidebar.py` and `src/ui/state.py` validates the entered API key against the backend (`GET /api/v1/analytics/summary`) and stores it server-side in `st.session_state`; backend RBAC remains authoritative on every API call.
