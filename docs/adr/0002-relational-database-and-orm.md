# ADR 0002: Relational Database and ORM Selection (PostgreSQL + SQLAlchemy 2.0 & Alembic)

## Status

Status: **Accepted**

## Context

The Customer Support Intelligence Platform manages relational entities with strict referential integrity constraints: Customers, Tickets, Users/Agents, Departments, SLA Policies, Predictions, and Message Threads.
The storage solution must provide:

1. **Strict ACID guarantees** for ticket status transitions, agent assignments, and audit logs.
2. **Advanced Indexing and Analytical Querying** (e.g., SLA deadline lookups, filtering by priority and status, time-window aggregations for MTTR).
3. **Database Migration Management** to safely evolve schemas over time across development, staging, and production environments.

We evaluated database options (PostgreSQL vs. MongoDB vs. MySQL) and Python ORM solutions (SQLAlchemy 2.0 vs. Tortoise ORM vs. Django ORM).

## Decision

We select **PostgreSQL 16** as the relational database engine, coupled with **SQLAlchemy 2.0** as the ORM / query builder and **Alembic** for schema migrations.

### Rationale

1. **Relational Rigor & Rich Typing:** PostgreSQL enforces foreign key constraints, unique constraints, check constraints, and provides native UUID generation (`uuid-ossp`) and `JSONB` indexing for flexible metadata payloads.
2. **SQLAlchemy 2.0 Modernization:** SQLAlchemy 2.0 establishes a fully typed declarative syntax (`Mapped`, `mapped_column`), unified query patterns (`select()`), and supports both synchronous and asynchronous drivers (`asyncpg` / `psycopg3`).
3. **Repository Pattern Decoupling:** By encapsulating SQLAlchemy session queries inside explicit repository classes (`TicketRepository`, `CustomerRepository`), business logic remains testable with mocks or in-memory SQLite fixtures.
4. **Reliable Schema Evolution via Alembic:** Alembic provides automated migration autogeneration by inspecting declarative model metadata against the live database catalog, guaranteeing reproducible schema evolution.

## Consequences

### Positive

- Rock-solid transactional safety preventing race conditions during simultaneous ticket assignment or state change.
- Native composite indexing (`status`, `sla_status`, `sla_resolution_deadline`) accelerates SLA sweep queries from seconds to single-digit milliseconds.
- Industry-standard migration history tracked via versioned migration scripts in source control.

### Negative

- Higher initial configuration complexity compared to schema-less document stores (MongoDB).
- Requires careful connection pooling management (`pool_size`, `max_overflow`, `pool_pre_ping`) under high concurrency.

## Alternatives Considered

- **MongoDB (NoSQL Document Store):** Rejected because customer support data is inherently relational (agents, departments, categories, SLAs). Maintaining multi-document transactions and foreign key integrity in MongoDB adds unnecessary application-level complexity.
- **Tortoise ORM:** While designed natively for async Python, it lacks the battle-tested ecosystem, migration tooling maturity, and enterprise adoption of SQLAlchemy.

## Implementation Alignment

- **Database, ORM & Migrations:** **PostgreSQL 16**, **SQLAlchemy 2.0** (`Mapped`, `mapped_column`, declarative models in `src/database/models.py`), and **Alembic** (`alembic/versions/0001_initial_initial_schema.py`) are implemented. Connection pooling and SQLite test compatibility are configured in `src/database/session.py` using synchronous `psycopg2-binary` (not `asyncpg`/`psycopg3`).
- **Primary Keys & Users Representation:** All five implemented tables use **integer autoincrement primary keys (`Integer` / `SERIAL`)**, not UUIDs. There is no `users` table in the current schema; `tickets.assigned_to` and `ticket_events.triggered_by` are stored as nullable strings (`String(120)` and `String(100)`).
- **Implemented Tables (5 tables):**
  1. `customers` — customer profiles (`id`, `name`, `email`, `phone`, `created_at`).
  2. `tickets` — core ticket state, ML predictions, independent `category_confidence`/`priority_confidence`, `priority_override`, `requires_human_review`, dual SLA statuses/deadlines, `llm_summary`, and `suggested_response`.
  3. `ticket_messages` — `CUSTOMER` and `AGENT` messages.
  4. `ticket_events` — immutable lifecycle audit log (added per [ADR 0007](0007-audit-trail-and-event-sourcing.md)).
  5. `model_evaluations` — persisted Category and Priority 4-model benchmark metrics and confusion matrices.
- **Referential Integrity & Repositories:** Foreign keys use `ondelete="RESTRICT"` with `passive_deletes=True` and repository classes (`CustomerRepository`, `TicketRepository`, `TicketMessageRepository`, `TicketEventRepository`, `ModelEvaluationRepository`) in `src/database/repository.py`.
