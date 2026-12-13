# Architecture Decision Records (ADRs)

This directory contains the formal records of architectural decisions made for the **Customer Support Intelligence Platform**, following the [Michael Nygard ADR standard](https://thinkrelevance.com/blog/2011/11/15/documenting-architecture-decisions).

## ADR Index

| ADR | Title | Status | Implementation Alignment | Date |
| :--- | :--- | :---: | :--- | :---: |
| [ADR 0001](0001-backend-framework-selection.md) | Backend Framework Selection (FastAPI vs. Django vs. Flask) | **Accepted** | FastAPI implemented; query-driven SLA (no Celery/Redis) & sync `psycopg2` ORM | 2026-09-19 |
| [ADR 0002](0002-relational-database-and-orm.md) | Relational Database & ORM Selection (PostgreSQL + SQLAlchemy 2.0 & Alembic) | **Accepted** | PostgreSQL 16 + SQLAlchemy 2.0 + Alembic implemented with 5 integer-PK tables | 2026-09-19 |
| [ADR 0003](0003-asynchronous-task-processing-and-sla-engine.md) | Asynchronous Task Processing & SLA Engine (Celery + Redis vs. Alternatives) | **Accepted** | Query-driven $O(1)$ dual Response/Resolution SLA engine implemented | 2026-09-19 |
| [ADR 0004](0004-two-tier-ml-and-llm-strategy.md) | Hybrid Two-Tier Machine Learning & Generative AI Strategy | **Accepted** | Category + Priority 4-model benchmark (`0.65` gates, no sentiment) + single-call HITL LLM | 2026-09-19 |
| [ADR 0005](0005-authentication-and-rbac-architecture.md) | Authentication & Role-Based Access Control (RBAC) Architecture | **Accepted** | Interim `X-API-Key` (`AGENT`/`SUPERVISOR`) via `ActorContext` + `require_roles()` seam; JWT/bcrypt deferred | 2026-09-19 |
| [ADR 0006](0006-frontend-architecture-evolution.md) | Frontend Architecture Evolution (Streamlit for MVP to React Modernization) | **Accepted** | Decoupled Streamlit UI (`src/ui/`) implemented via REST API; React SPA remains optional future step | 2026-09-19 |
| [ADR 0007](0007-audit-trail-and-event-sourcing.md) | Audit Trail & SLA Event Tracking via Immutable Event Log Pattern | **Accepted** | `tickets` state + immutable `ticket_events` log implemented (integer PKs, string `triggered_by`, no `closed_at` column) | 2026-09-19 |
