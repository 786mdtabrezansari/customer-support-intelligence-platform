# Business Requirements Document (BRD)

## Customer Support Intelligence Platform

**Document Version:** 3.0.0  
**Status:** Reconciled & Approved  
**Author:** Python Backend & ML Systems Engineer  
**Target Audience:** Engineering, Product Management, Support Operations, Technical Interviewers  

---

## 1. Document Purpose and Scope

This Business Requirements Document (BRD) defines the finalized business objectives, functional and non-functional requirements, lifecycle rules, role boundaries, and acceptance criteria for the **Customer Support Intelligence Platform (CSIP)**. It reconciles the original v2.0.0 baseline requirements with the verified production-style implementation across the FastAPI backend, PostgreSQL 16 persistence tier, Scikit-learn ML pipeline, single-call SLA-aware LLM assistant, and decoupled Streamlit UI.

Where original baseline proposals differ from the delivered system, this document explicitly marks each requirement as **Implemented**, **Partially Implemented**, **Planned / Deferred**, or **Not Implemented**.

---

## 2. Business Background and Problem Statement

Enterprise customer support operations receive inquiries across multiple channels (`WEB`, `EMAIL`, `CHAT`, `WHATSAPP`). Manual triage creates four recurring operational bottlenecks:

1. **Manual Triage Latency:** Agents spend substantial time reading, categorizing, and routing incoming complaints before any resolution work begins.
2. **Subjective Prioritization:** Urgent financial or outage complaints risk sitting behind low-impact questions when priority is assigned inconsistently.
3. **Reactive SLA Tracking:** Polling-based or manual SLA monitoring often alerts teams only after deadlines have already passed.
4. **Context Overload:** Long or urgent complaint threads slow down agent comprehension and risk inconsistent customer expectations if replies promise unrealistic timelines.

---

## 3. Business Objectives

- **Data-Driven Model Selection:** Train and benchmark four candidate ML classifiers (`LogisticRegression`, `MultinomialNB`, `CalibratedLinearSVC`, `RandomForest`) across Accuracy, Precision (Macro), Recall (Macro), F1-Score (Macro), and Confusion Matrices before selecting winning models for Category and Priority prediction.
- **Automated Confidence-Gated Routing:** Route incoming tickets deterministically to operational departments (`PAYMENTS`, `LOGISTICS`, `ACCOUNTS`, `TECHNICAL`) with independent `0.65` confidence gates and fail-closed fallbacks (`TECHNICAL` department, `MEDIUM` priority) plus human-review flagging.
- **Real-Time Dual SLA Visibility:** Calculate First Response and Resolution SLA deadlines and live compliance states (`ON_TRACK`, `APPROACHING_DEADLINE`, `BREACHED`) deterministically on query in $O(1)$ time without external message brokers.
- **Human-in-the-Loop (HITL) LLM Assistance:** Provide concise 2-sentence complaint summaries, SLA urgency banners, recommended next actions, and editable reply drafts via a single direct LLM call (with offline deterministic template fallback and DB caching), never auto-sending replies.
- **Role-Separated Operations & Self-Service:** Provide an unauthenticated public Customer Portal for ticket submission and sanitized status tracking, separated from an authenticated Staff Console (`AGENT` and `SUPERVISOR`) with an application-managed append-only lifecycle audit trail.

---

## 4. Stakeholders and User Roles

| Persona / Role | Description | Active System Role | Primary Goals |
| :--- | :--- | :--- | :--- |
| **Customer** | End user submitting or tracking a support inquiry | `CUSTOMER` (Public, unauthenticated) | Submit multi-channel tickets, receive `CS-XXXXX` tracking number, and check sanitized status and SLA countdowns using tracking number + email. |
| **Support Agent** | Frontline support specialist handling queued tickets | `AGENT` (`X-API-Key`) | View SLA-prioritized queue, inspect ML tags and audit history, generate/edit HITL LLM replies, post replies, escalate (without priority change), resolve, and close tickets. |
| **Support Supervisor** | Team lead / operations supervisor | `SUPERVISOR` (`X-API-Key`) | All `AGENT` capabilities plus assigning tickets to agents, overriding priority on creation or via lifecycle actions, and escalating with priority changes. |
| **Platform / ML Engineer** | Backend & ML maintainer / technical interviewer | CLI / Offline Ops | Run reproducible ML training (`src.ml.train`), seed benchmarks (`src.database.seed`), manage Alembic migrations, and inspect OpenAPI/test suites. |

*Planned / Future Roles ([ADR 0005](adr/0005-authentication-and-rbac-architecture.md)):* Granular `CUSTOMERS`, `AGENTS`, `MANAGERS`, and `ADMINS` user accounts with JWT + `bcrypt` login are **Planned / Deferred**; current staff authentication uses shared `AGENT_API_KEY` and `SUPERVISOR_API_KEY` credentials.

---

## 5. Project Scope

| Dimension | In-Scope (Implemented) | Out-of-Scope / Future |
| :--- | :--- | :--- |
| **Backend & API** | FastAPI REST API (`/health`, `/api/v1/*`), Pydantic v2 strict schemas, centralized HTTP error mapping (`401`, `403`, `404`, `409`, `422`, `429`) | GraphQL, gRPC, monolithic frameworks |
| **Database** | PostgreSQL 16 + SQLAlchemy 2.0-style ORM (`sqlalchemy==2.1.9` pinned in `requirements.txt` / `.venv`) + Alembic migrations across 5 relational tables (`customers`, `tickets`, `ticket_messages`, `ticket_events`, `model_evaluations`) | NoSQL stores, multi-region sharding, `users` table (future ADR 0005) |
| **Machine Learning** | TF-IDF (`ngram_range=(1,2)`, `max_features=5000`) + 4-model benchmarking and serving for **Category (6 classes)** and **Priority (4 classes)** | **Sentiment analysis** (explicitly excluded from final scope); deep neural networks / Transformers |
| **LLM Integration** | Single-call SLA-aware OpenAI JSON-mode assistant with offline deterministic `template-fallback` and DB `"cached"` reuse | Autonomous multi-agent loops (LangGraph, CrewAI), auto-sending replies |
| **SLA Engine** | Query-driven $O(1)$ dual Response & Resolution SLA evaluation with `0.75` approaching threshold and event-time freeze | Celery/Redis background workers (future webhook scale-out per ADR 0003) |
| **User Interface** | Decoupled Streamlit UI (`src/ui/`) communicating solely via REST (`SupportAPIClient`): Public Customer Portal + Staff Console | React / Next.js SPA (optional future evolution per ADR 0006) |

---

## 6. Business Workflows

### 6.1 End-to-End Ticket Intake, Triage, and Operations Flow

```mermaid
flowchart TD
    Customer[Customer / Staff Caller] -->|POST /api/v1/tickets| API[FastAPI REST Gateway]
    API -->|Optional Supervisor Check| Auth{priority_override?}
    Auth -->|Non-null & Not Supervisor| Err403[HTTP 403 Forbidden]
    Auth -->|Allowed| Predict[PredictionService: TF-IDF + Category & Priority Models]
    Predict --> Gate[RoutingService: Independent 0.65 Confidence Gates]
    Gate -->|Cat conf < 0.65| DeptFB[Department = TECHNICAL]
    Gate -->|Cat conf >= 0.65| DeptMap[Deterministic Category -> Department]
    Gate -->|Prio conf < 0.65 & no override| PrioFB[Priority = MEDIUM]
    Gate -->|Prio conf >= 0.65 or override| PrioOK[Effective Priority]
    DeptFB & DeptMap & PrioFB & PrioOK --> SLA[Compute Dual UTC SLA Deadlines]
    SLA --> DB[(PostgreSQL 16: customers, tickets, ticket_messages, ticket_events)]
    DB -->|201 Created + CS-XXXXX| Customer
    DB -->|GET /api/v1/tickets & /analytics/summary| UI[Streamlit Staff Console]
    UI -->|POST /summarize| LLM[Single-Call LLM / Template Fallback / Cache]
    LLM -->|Editable Draft| UI
```

---

## 7. Functional Requirements

| ID | Requirement | Status |
| :--- | :--- | :--- |
| **BR-001** | **Multi-Channel Ticket Intake:** Accept ticket submissions via `POST /api/v1/tickets` with `customer_name` (1–150 chars), `customer_email`, optional `customer_phone` (max 30), `subject` (1–255), `description` (1–10,000), and `channel` (`WEB`, `EMAIL`, `CHAT`, `WHATSAPP`). Reject blank or punctuation-only text (`422`). | **Implemented** |
| **BR-002** | **Unique Tracking Identifier:** Generate a unique human-readable tracking number formatted as `CS-XXXXX` (derived from `10000 + ticket.id`, e.g., `CS-10001`) atomically during ticket creation. | **Implemented** |
| **BR-003** | **Public Customer Ticket Status Lookup:** Provide `POST /api/v1/tickets/status` requiring both `ticket_number` (`^CS-\d+$`) and `customer_email`, using constant-time normalized email comparison, returning sanitized customer-safe status and SLA data, uniform `404` on missing/mismatch, and `429` rate limiting. | **Implemented** |
| **BR-004** | **Staff Queue & Detail Inspection:** Provide paginated staff queue retrieval (`GET /api/v1/tickets`) with filtering (`status`, `priority`, `department`, `sla_status`, `requires_human_review`, `customer_id`, `assigned_to`, `search`) and full detail inspection (`GET /api/v1/tickets/{ticket_identifier}`) including messages, audit events, and live SLA metrics. | **Implemented** |
| **BR-005** | **Health & Readiness Probe:** Expose public `GET /health` reporting PostgreSQL connectivity (`database_connected`) and ML model warmup status (`models_loaded`) as `ok` or `degraded`. | **Implemented** |
| **BR-006** | **ML Read-Only Triage Preview:** Expose `POST /api/v1/ml/predict` for staff to preview category, priority, confidence scores, human-review flag, department routing, and SLA policy hours without persisting a ticket. | **Implemented** |
| **BR-007** | **Persisted ML Benchmark Retrieval:** Expose `GET /api/v1/ml/benchmarks` returning persisted Category and Priority evaluation rows and best-model selections from `model_evaluations`. | **Implemented** |
| **BR-008** | **Operational & MTTR Analytics:** Expose `GET /api/v1/analytics/summary` returning total/open/high-critical counts, live SLA health counts, distributions by category/priority/department/status, overall `mttr_hours`, `mttr_by_category`, and `mttr_by_department`. | **Implemented** |
| **BR-009** | **Streamlit Customer Portal:** Provide unauthenticated **Submit Ticket** and **Track Ticket Status** views in the Streamlit UI (`src/ui/components/customer_portal.py`) communicating strictly via REST API. | **Implemented** |
| **BR-010** | **Streamlit Staff Console:** Provide authenticated **KPI Header**, **Agent Workbench**, **Model Benchmarks** (with **Refresh Benchmarks**, CLI retraining instructions; no in-UI retraining button), and **Operational Analytics** (with **Refresh Analytics**). | **Implemented** |
| **BR-011** | **Sentiment Analysis:** Predict customer sentiment or display sentiment charts/models. | **Not Implemented (Removed from Scope)** |

---

## 8. Non-Functional Requirements

| ID | Requirement | Status & Evidence |
| :--- | :--- | :--- |
| **NFR-001** | **Inference Latency Target:** Ticket ML inference is designed for sub-50 ms execution (`PredictionService` warms artifacts into memory at startup; `inference_latency_ms` is measured per call). *Target metric; not an SLA guarantee under arbitrary host load.* | **Implemented (Design Target)** |
| **NFR-002** | **ACID Transactional Integrity:** Ticket mutations and audit event inserts commit atomically inside SQLAlchemy (`2.1.9`, 2.0-style ORM) transactions on PostgreSQL 16, with `ondelete="RESTRICT"` foreign keys preventing silent cascade deletion of customers, messages, or audit events. | **Implemented** |
| **NFR-003** | **UI-to-Backend Decoupling ([ADR 0006](adr/0006-frontend-architecture-evolution.md)):** The Streamlit UI (`src/ui/`) must communicate exclusively via HTTP REST (`SupportAPIClient`) and never import `src.database`, `src.services`, or `src.ml`. Verified via clean-subprocess import-isolation tests. | **Implemented** |
| **NFR-004** | **ML Reproducibility:** Training (`src/ml/train.py`) uses `random_state=42`, deterministic preprocessing (`src/ml/preprocessing.py`), and an 80/20 stratified split before TF-IDF fitting to prevent test leakage. | **Implemented** |
| **NFR-005** | **Automated Test Coverage:** Automated unit, API contract, UI AppTest, and PostgreSQL 16 integration tests use Python's standard-library **`unittest`** runner (replacing the original `pytest` proposal). | **Implemented (`unittest` Adaptation)** |
| **NFR-006** | **Secret & Error Hygiene:** API keys and DB credentials are loaded via Pydantic Settings (`src/core/config.py`), never rendered in UI/logs, and validated in constant time (`hmac.compare_digest()`). | **Implemented** |

---

## 9. Ticket Lifecycle Requirements

| ID | Requirement | Status |
| :--- | :--- | :--- |
| **BR-020** | **Lifecycle States:** Support six canonical ticket states: `OPEN`, `ASSIGNED`, `IN_PROGRESS`, `ESCALATED`, `RESOLVED`, `CLOSED`. | **Implemented** |
| **BR-021** | **Assignment (`POST /assign`):** Supervisors may assign active tickets (`OPEN`, `ASSIGNED`, `IN_PROGRESS`, `ESCALATED`) to an agent (`assigned_to`); `OPEN` tickets transition to `ASSIGNED`. | **Implemented** |
| **BR-022** | **Agent Reply (`POST /reply`):** Staff (`AGENT` or `SUPERVISOR`) may post `AGENT` replies on active tickets; `OPEN` or `ASSIGNED` tickets transition to `IN_PROGRESS`, and `first_responded_at` is recorded on the first reply. | **Implemented** |
| **BR-023** | **Escalation (`POST /escalate`):** Staff may escalate (or re-escalate) active tickets with a mandatory `reason` (1–1,000 chars) transitioning status to `ESCALATED`. Optional `new_priority` during escalation is restricted to `SUPERVISOR`. | **Implemented** |
| **BR-024** | **Resolution (`POST /resolve`):** Staff may resolve active tickets (`OPEN`, `ASSIGNED`, `IN_PROGRESS`, `ESCALATED`), setting status to `RESOLVED` and locking `resolved_at`. | **Implemented** |
| **BR-025** | **Closure (`POST /close`):** Staff may close only `RESOLVED` tickets, transitioning status to `CLOSED`. Closure time is persisted via `tickets.updated_at` and the `CLOSED` event's `created_at` (no separate `closed_at` DB column exists). | **Implemented** |
| **BR-026** | **Terminal Immutability (`409`):** Once `RESOLVED`, reply/assign/escalate/re-resolve actions are rejected with `409 Conflict`. Once `CLOSED`, all further lifecycle mutations are rejected with `409 Conflict`. | **Implemented** |

---

## 10. Category and Priority Intelligence Requirements

| ID | Requirement | Status |
| :--- | :--- | :--- |
| **BR-030** | **Supported Categories (6):** Classify tickets into `PAYMENT`, `REFUND`, `DELIVERY`, `CANCELLATION`, `ACCOUNT`, `TECHNICAL`. | **Implemented** |
| **BR-031** | **Supported Priorities (4):** Classify tickets into `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`. | **Implemented** |
| **BR-032** | **Multi-Model Benchmarking:** Train and evaluate `LogisticRegression`, `MultinomialNB`, `CalibratedLinearSVC`, and `RandomForest` independently for Category and Priority, selecting winners by 5-fold Stratified CV Macro-F1. | **Implemented** |
| **BR-033** | **Independent Two-Gate Confidence Safeguards (`0.65`):** Evaluate `category_confidence` and `priority_confidence` independently against `CONFIDENCE_THRESHOLD` (`0.65`): if `category_confidence < 0.65` (or missing), route department to **`TECHNICAL`**; if `priority_confidence < 0.65` (or missing) and no Supervisor override is supplied, assign priority **`MEDIUM`**; if either confidence score `< 0.65`, set `requires_human_review = True`. | **Implemented** |
| **BR-034** | **Deterministic Department Mapping:** Map high-confidence categories deterministically: `PAYMENT`/`REFUND` $\rightarrow$ `PAYMENTS`; `DELIVERY`/`CANCELLATION` $\rightarrow$ `LOGISTICS`; `ACCOUNT` $\rightarrow$ `ACCOUNTS`; `TECHNICAL` $\rightarrow$ `TECHNICAL`. | **Implemented** |

---

## 11. SLA Requirements

| ID | Requirement | Status |
| :--- | :--- | :--- |
| **BR-040** | **Dual SLA Policy Matrix:** Set UTC `sla_response_deadline` and `sla_resolution_deadline` from `created_at` by effective priority: `CRITICAL` (**1h** response / **4h** resolution); `HIGH` (**4h** response / **12h** resolution); `MEDIUM` (**12h** response / **24h** resolution); `LOW` (**24h** response / **48h** resolution). | **Implemented** |
| **BR-041** | **Query-Driven Compliance Thresholds:** Compute `ON_TRACK` (`< 75%` elapsed), `APPROACHING_DEADLINE` (`75%` to `< 100%`), and `BREACHED` (`reference_time >= deadline`) dynamically on query in $O(1)$ time using `APPROACHING_SLA_RATIO=0.75`. | **Implemented** |
| **BR-042** | **SLA Freeze & Breach Preservation:** Freeze Response SLA permanently at `first_responded_at` and Resolution SLA permanently at `resolved_at`, preserving historical breaches and disallowing priority overrides that would alter an already-frozen Response SLA outcome. | **Implemented** |

---

## 12. Authentication and Authorization Requirements

| ID | Requirement | Status |
| :--- | :--- | :--- |
| **BR-050** | **Interim Staff API-Key Auth:** Protect all staff endpoints with `X-API-Key` validated in constant time (`hmac.compare_digest()`) against `AGENT_API_KEY` and `SUPERVISOR_API_KEY`, failing closed (`401`) when missing, invalid, or unconfigured. | **Implemented** |
| **BR-051** | **Supervisor-Only Controls (`403`):** Restrict `priority_override` on ticket creation, `POST /assign`, `PATCH /priority`, and `new_priority` on `POST /escalate` to `SUPERVISOR`; `AGENT` attempts fail with `403 Forbidden`. | **Implemented** |
| **BR-052** | **Public Rate-Limited Lookup:** Protect `POST /api/v1/tickets/status` with a per-process sliding-window rate limiter (`10` requests / `60s` per client IP returning `429` with `Retry-After`) and uniform `404` responses. | **Implemented (Interim)** |
| **BR-053** | **User Accounts, JWT & `bcrypt` ([ADR 0005](adr/0005-authentication-and-rbac-architecture.md)):** Per-user login, `users` table, `bcrypt` password hashing, and stateless JWT Bearer tokens for `CUSTOMERS`, `AGENTS`, `MANAGERS`, and `ADMINS`. | **Planned / Deferred** |

---

## 13. Reporting and Audit Requirements

| ID | Requirement | Status |
| :--- | :--- | :--- |
| **BR-060** | **Application-Managed Append-Only Audit Trail ([ADR 0007](adr/0007-audit-trail-and-event-sourcing.md)):** Record append-only `ticket_events` rows atomically in the same transaction for `TICKET_CREATED`, `TICKET_ASSIGNED`, `STATUS_CHANGE`, `PRIORITY_OVERRIDE`, `AGENT_REPLY`, `ESCALATED`, `RESOLVED`, and `CLOSED`. (`TicketEventRepository` exposes no update/delete methods and `ondelete="RESTRICT"` blocks cascade deletion; no DB triggers block privileged direct SQL.) | **Implemented** |
| **BR-061** | **MTTR Analytics:** Compute overall `mttr_hours`, `mttr_by_category`, and `mttr_by_department` across resolved tickets with non-null `created_at` and `resolved_at`, clamping negative deltas to `0.0` and rounding to 2 decimal places. | **Implemented** |

---

## 14. LLM-Assisted Functionality

| ID | Requirement | Status |
| :--- | :--- | :--- |
| **BR-070** | **Single-Call SLA-Aware Summarization (`POST /summarize`):** Generate a 2-sentence summary, SLA urgency banner, deterministic `suggested_action`, and SLA-aligned `suggested_reply` via a single JSON-mode OpenAI call (`OPENAI_MODEL`, default `gpt-4o-mini`). | **Implemented** |
| **BR-071** | **Deterministic Offline Fallback & Cache:** Fall back to `template-fallback` when `OPENAI_API_KEY` is blank or OpenAI fails, and reuse persisted `llm_summary`/`suggested_response` (`source="cached"`, `model_used="cached-draft"`) unless `force_regenerate=true`. | **Implemented** |
| **BR-072** | **Human-in-the-Loop Draft Safety:** Never auto-send AI replies; require explicit agent review/confirmation in the Streamlit workbench and protect manually edited drafts from silent overwrite. | **Implemented** |

---

## 15. Acceptance Criteria

1. Public customers can submit tickets via `POST /api/v1/tickets` (or Streamlit Customer Portal), receive a `CS-XXXXX` tracking number, and look up sanitized status via `POST /api/v1/tickets/status` with uniform `404` on mismatch and `429` throttling.
2. ML inference classifies Category and Priority independently, applying `0.65` confidence gates (`TECHNICAL` department fallback, `MEDIUM` priority fallback, `requires_human_review=True`).
3. Dual Response and Resolution SLAs compute accurately in $O(1)$ time, freeze at `first_responded_at` and `resolved_at`, and enforce `409 Conflict` on invalid post-resolution/post-close transitions.
4. `AGENT` and `SUPERVISOR` RBAC boundaries are enforced server-side (`401`/`403`), with all lifecycle changes persisted atomically to `tickets` and `ticket_events`.
5. `LLMService` returns valid structured summaries/drafts in both OpenAI and offline fallback modes without auto-sending replies.
6. Streamlit UI passes ADR 0006 import-isolation verification with zero direct imports of `src.database`, `src.services`, or `src.ml`.

---

## 16. Assumptions and Constraints

- PostgreSQL 16 is the primary relational database for runtime/integration; unit tests may use in-memory/file SQLite where isolated.
- `AGENT_API_KEY` and `SUPERVISOR_API_KEY` are shared interim credentials; `triggered_by` records `"CUSTOMER"`, `"AGENT"`, or `"SUPERVISOR"` rather than individual user IDs.
- Sentiment analysis is intentionally excluded across all layers.
- ML model retraining is performed offline via CLI (`python -m src.ml.train` followed by `python -m src.database.seed`), not via an HTTP endpoint.

---

## 17. Dependencies

- **Runtime:** Python `3.11+` (verified `3.11.9`), FastAPI, Uvicorn, Pydantic v2, Pydantic Settings, SQLAlchemy `2.x`, `psycopg2-binary`, Alembic, Scikit-learn, Pandas, NumPy, Joblib, `httpx`, Streamlit, Plotly.
- **Infrastructure:** PostgreSQL 16 (Docker container `customer_support_pg16` or local server) and optional OpenAI API key (`OPENAI_API_KEY`).

---

## 18. Current Limitations

- **Interim Authentication:** Shared `AGENT_API_KEY` / `SUPERVISOR_API_KEY` instead of per-user JWT + `bcrypt` accounts.
- **In-Memory Rate Limiter:** Sliding-window `429` limiter on `/api/v1/tickets/status` is per-process and resets on server restart (not shared across multi-worker deployments).
- **No `closed_at` Column:** Ticket closure time is recorded via `tickets.updated_at` and the `CLOSED` `ticket_events` row (`closed_at` in `TicketDetailResponse` is `null`).
- **Cached LLM Provenance:** `tickets` stores `llm_summary` and `suggested_response` without separate model/source columns, so cached hits return `source="cached"` and `model_used="cached-draft"`.
- **UI Live SLA Window:** Live SLA queue sorting/filtering in the Agent Workbench operates over the fetched window (up to 200 tickets) rather than full-table SQL sorting on live elapsed ratio.

---

## 19. Future Enhancements

- **ADR 0005 Full Auth:** Add `users` table, `bcrypt` password hashing, JWT login/refresh endpoints, and per-user `triggered_by` audit IDs.
- **Distributed Rate Limiting:** Move customer lookup throttling to Redis/API-gateway rate limiting for multi-worker deployments.
- **Outbound Breach Webhooks (ADR 0003):** Add optional Celery/Redis or cron worker for push SLA breach notifications without changing core query-driven SLA math.
- **Dedicated `closed_at` Column:** Add an Alembic migration if explicit `closed_at` persistence separate from `updated_at` is required.
- **React / Next.js Frontend (ADR 0006):** Optional SPA consuming the existing `/api/v1/*` OpenAPI contracts.

---

## 20. Requirement Traceability Summary

| BRD Range | SAD Section(s) | ADR Reference(s) | Primary Modules |
| :--- | :--- | :--- | :--- |
| `BR-001` – `BR-010` | §6, §7, §8, §11 | ADR 0001, ADR 0006 | `src/api/routes/`, `src/ui/` |
| `BR-020` – `BR-026` | §16, §18 | ADR 0002, ADR 0007 | `src/services/ticket_service.py`, `src/database/models.py` |
| `BR-030` – `BR-034` | §13, §14, §15 | ADR 0004 | `src/ml/train.py`, `src/services/prediction_service.py`, `src/services/routing_service.py` |
| `BR-040` – `BR-042` | §17 | ADR 0003 | `src/services/routing_service.py`, `src/services/ticket_service.py` |
| `BR-050` – `BR-053` | §12, §22 | ADR 0005 | `src/api/auth.py`, `src/api/dependencies.py` |
| `BR-060` – `BR-061` | §9, §18 | ADR 0002, ADR 0007 | `src/database/models.py`, `src/services/ticket_service.py` |
| `BR-070` – `BR-072` | §19 | ADR 0004 | `src/services/llm_service.py`, `src/ui/components/agent_workbench.py` |

---
*End of Business Requirements Document v3.0.0.*
