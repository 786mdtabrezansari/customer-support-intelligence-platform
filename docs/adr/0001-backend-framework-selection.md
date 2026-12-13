# ADR 0001: Backend Framework Selection (FastAPI vs. Django vs. Flask)

## Status

Status: **Accepted**

## Context

The Customer Support Intelligence Platform requires a high-performance, asynchronous-capable REST API backend. The system must ingest high-volume multi-channel support tickets, invoke ML inference pipelines with minimal latency overhead, support real-time SLA deadline evaluation, and strictly validate complex JSON payloads.

We evaluated three Python web frameworks:

1. **Django (with Django REST Framework - DRF):** Highly mature, "batteries-included" with built-in ORM, admin panel, and auth.
2. **Flask:** Lightweight, unopinionated microframework with a vast third-party plugin ecosystem.
3. **FastAPI:** Modern, asynchronous web framework built on Starlette and Pydantic, featuring native ASGI concurrency and automatic OpenAPI schema generation.

## Decision

We choose **FastAPI** as the primary backend web framework for the Customer Support Intelligence Platform.

### Rationale

1. **Asynchronous Throughput & Concurrency:** FastAPI is built natively on Starlette and `asyncio`, offering near-Go/NodeJS throughput benchmarks. This is critical for non-blocking I/O when orchestrating database calls, Redis queue pushes, and external LLM API invocations.
2. **First-Class Data Validation (Pydantic v2):** Ticket intake schemas, customer records, and ML prediction payloads are rigorously validated using type hints. Pydantic v2 compiles to Rust, reducing serialization and parsing overhead by up to 80% compared to Django REST Framework serializers.
3. **Automated Interactive Documentation:** FastAPI automatically generates interactive Swagger UI (`/docs`) and ReDoc (`/redoc`) specifications directly from Python type annotations, streamlining frontend integration and API consumer onboarding.
4. **Clean Dependency Injection System:** FastAPI's `Depends` mechanism allows modular injection of database sessions, authentication credentials, and role guards without tight coupling.

## Consequences

### Positive

- High I/O concurrency handling thousands of concurrent ticket status checks.
- Rapid developer velocity with automatic serialization and type checking.
- Native compatibility with modern asynchronous database drivers (`asyncpg`).
- Self-documenting API compliant with OpenAPI 3.1.

### Negative

- Lacks a built-in admin panel like Django; operational administration must be handled via custom endpoints or the Streamlit management UI.
- Requires explicit component choices for ORM, migrations, and background workers rather than relying on a monolithic framework ecosystem.

## Alternatives Considered

- **Django / DRF:** Rejected due to heavyweight synchronous legacy architecture, higher memory footprint, and slower serialization speed compared to Pydantic v2.
- **Flask:** Rejected due to lack of native async support, absence of integrated data validation, and requirement for multiple disparate extensions (Flask-RESTful, Marshmallow, Flask-JWT-Extended) that complicate long-term maintenance.

## Implementation Alignment

- **Active Backend Framework:** **FastAPI** is implemented in `src/api/main.py` (`create_app()`) with modular routers under `src/api/routes/` (`health.py`, `tickets.py`, `ml.py`, `llm.py`, `analytics.py`), Pydantic v2 schemas in `src/schemas/`, OpenAPI `/docs` and `/redoc`, and centralized exception mapping in `src/api/exceptions.py`.
- **SLA Processing Clarification:** Note that the original Rationale mention of "Redis queue pushes" reflects pre-ADR 0003 framing. Per [ADR 0003](0003-asynchronous-task-processing-and-sla-engine.md), **Celery and Redis are not implemented or used**; SLA deadlines and live statuses are computed deterministically on query inside `src/services/routing_service.py` and `src/services/ticket_service.py`.
- **Database Driver & Endpoint Execution:** Route handlers execute synchronously using FastAPI's threadpool with synchronous SQLAlchemy 2.0 sessions over `psycopg2-binary` (`src/database/session.py`), rather than `asyncpg`. `httpx` is used by `LLMService` for single-call OpenAI requests and by the Streamlit UI REST client.
