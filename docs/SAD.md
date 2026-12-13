# System Architecture Document (SAD)

## Customer Support Intelligence Platform

**Document Version:** 3.0.0  
**Status:** Reconciled & Approved  
**Author:** Python Backend & ML Systems Engineer  
**Target Audience:** Software Engineers, ML Engineers, Technical Interviewers  

---

## 1. Document Purpose and Scope

This System Architecture Document (SAD) describes the verified technical architecture of the **Customer Support Intelligence Platform (CSIP)**. It reconciles the v2.0.0 baseline design with the implemented FastAPI backend, PostgreSQL 16 schema, Scikit-learn two-gate ML pipeline, single-call SLA-aware LLM assistant, and REST-isolated Streamlit frontend, cross-referenced against [BRD.md](BRD.md) and ADRs [0001](adr/0001-backend-framework-selection.md)–[0007](adr/0007-audit-trail-and-event-sourcing.md).

Implemented components are documented directly from source; future capabilities (such as JWT/`bcrypt` auth or a React SPA) are explicitly labeled **Planned / Future**.

---

## 2. Architecture Overview

CSIP follows a strict three-tier REST-decoupled architecture:

1. **Presentation Tier (`src/ui/`):** Streamlit application (`:8501`) communicating exclusively over HTTP JSON (`/health`, `/api/v1/*`) via `SupportAPIClient` (`httpx`).
2. **Application & Intelligence Tier (`src/api/`, `src/services/`, `src/ml/`):** FastAPI ASGI gateway (`:8000`) enforcing `X-API-Key` RBAC, Pydantic v2 validation, deterministic two-gate ML routing, $O(1)$ dual-SLA calculation, lifecycle state-machine enforcement, and single-call HITL LLM summarization.
3. **Persistence Tier (`src/database/`, `alembic/`, `saved_models/`):** PostgreSQL 16 relational database managed with SQLAlchemy 2.0 ORM and Alembic migrations, alongside serialized Scikit-learn/Joblib ML artifacts.

---

## 3. Architecture Principles and Key Decisions

1. **REST-Only Frontend Isolation ([ADR 0006](adr/0006-frontend-architecture-evolution.md)):** `src/ui/` never imports `src.database`, `src.services`, or `src.ml`.
2. **Query-Driven $O(1)$ Dual SLA ([ADR 0003](adr/0003-asynchronous-task-processing-and-sla-engine.md)):** No Celery or Redis workers; Response and Resolution SLA status/countdowns are computed deterministically at read/mutation time.
3. **Independent Two-Gate Confidence Safeguards ([ADR 0004](adr/0004-two-tier-ml-and-llm-strategy.md)):** Category (`TECHNICAL` fallback) and Priority (`MEDIUM` fallback) each enforce an independent `0.65` confidence gate. Sentiment analysis is excluded from scope.
4. **Single-Call HITL LLM ([ADR 0004](adr/0004-two-tier-ml-and-llm-strategy.md)):** Direct JSON-mode OpenAI call with offline deterministic `template-fallback` and DB `"cached"` reuse; no autonomous agents and no auto-sending.
5. **State Table + Append-Only Audit Trail ([ADR 0007](adr/0007-audit-trail-and-event-sourcing.md)):** Current state lives in `tickets`; every lifecycle transition appends a `ticket_events` row atomically within the same DB transaction (`TicketEventRepository` provides no update/delete methods and `ondelete="RESTRICT"` prevents cascade deletion, though no DB-level triggers block privileged direct SQL).
6. **Swappable Auth Seam ([ADR 0005](adr/0005-authentication-and-rbac-architecture.md)):** Interim `X-API-Key` credentials (`AGENT`, `SUPERVISOR`) resolve into `ActorContext` behind `require_roles()`, preserving a clean upgrade seam for future JWT + `bcrypt`.

---

## 4. Technology Stack and Verified Versions

Verified against `.venv` and `requirements.txt`:

| Layer | Component | Verified Version | Usage in Application |
| :--- | :--- | :--- | :--- |
| **Language** | Python | `3.11.9` | Core runtime for backend, ML, and UI |
| **API Framework** | FastAPI / Uvicorn | `0.165.0` / `0.55.0` | REST gateway, OpenAPI `/docs` & `/redoc`, lifespan warmup |
| **Validation / Config** | Pydantic / `pydantic-settings` | `2.14.4` / `2.16.3` | Strict schemas (`extra="forbid"`) & `.env` validation |
| **Database** | PostgreSQL | `16` | Primary ACID relational store (`customer_support_pg16`) |
| **ORM & Migrations** | SQLAlchemy / Alembic / `psycopg2-binary` | `2.1.9` / `1.20.1` / `2.9.13` (exact pins in `requirements.txt` & `.venv`) | Sync SQLAlchemy 2.0-style declarative ORM + schema migrations |
| **ML & Data** | `scikit-learn` / `pandas` / `numpy` / `joblib` | `1.9.1` / `3.1.1` / `2.4.6` / `1.6.0` | TF-IDF + 4-model training, evaluation, and `.joblib` serving |
| **HTTP Client / LLM** | `httpx` | `0.29.0` | Direct OpenAI chat-completions calls & UI `SupportAPIClient` |
| **Frontend UI** | Streamlit / Plotly | `1.68.0` / `7.2.0` | Customer Portal, Agent Workbench, Benchmarks & Analytics |
| **Testing** | Python `unittest` | Stdlib (`3.11.9`) | Unit, API route, AppTest UI, isolation, and PG16 E2E tests |

*(Note: `matplotlib`, `seaborn`, `ipykernel`, `nbformat`, and `nbclient` are installed in `.venv` for offline notebooks; `pytest` is not used.)*

---

## 5. System Context

```mermaid
flowchart LR
    Customer[Public Customer] -->|Browser :8501| StreamlitUI[Streamlit Frontend]
    Staff[Support Agent / Supervisor] -->|Browser :8501| StreamlitUI
    APIClient[External REST / OpenAPI Client] -->|HTTP JSON :8000| FastAPI[FastAPI Backend]
    StreamlitUI -->|HTTP REST via SupportAPIClient| FastAPI
    FastAPI -->|SQLAlchemy 2.0 / psycopg2| PG[(PostgreSQL 16)]
    FastAPI -->|In-Memory Joblib| Models[(saved_models/*.joblib)]
    FastAPI -->|Optional HTTPS JSON| OpenAI[OpenAI Chat Completions API]
```

---

## 6. Component Architecture

```mermaid
flowchart TD
    subgraph UI["Frontend Tier (src/ui/) — ADR 0006 Isolated"]
        App[app.py & sidebar.py]
        Portal[customer_portal.py]
        KPI[kpi_header.py]
        WB[agent_workbench.py + workbench_logic.py]
        BM[model_benchmarks.py + analytics_logic.py]
        OA[operational_analytics.py + analytics_logic.py]
        Client[api_client.py: SupportAPIClient]
        App --> Portal & KPI & WB & BM & OA
        Portal & KPI & WB & BM & OA --> Client
    end

    subgraph API["FastAPI Gateway (src/api/)"]
        Main[main.py: lifespan & CORS]
        Auth[auth.py: X-API-Key, ActorContext, require_roles]
        Deps[dependencies.py: DI & SlidingWindowRateLimiter]
        Exc[exceptions.py: 401/403/404/409/422/429]
        Routes[routes/: health, tickets, ml, llm, analytics]
        Main --> Routes
        Routes --> Auth & Deps & Exc
    end

    subgraph Services["Domain & ML Services (src/services/ & src/ml/)"]
        TicketSvc[TicketService]
        PredSvc[PredictionService]
        RouteSvc[RoutingService: Gates + O1 Dual SLA]
        LLMSvc[LLMService]
        TicketSvc --> PredSvc & RouteSvc
        PredSvc --> RouteSvc
    end

    subgraph Data["Persistence & Artifacts"]
        Repos[repository.py & session.py]
        DB[(PostgreSQL 16: 5 Tables)]
        Artifacts[(saved_models/)]
        Repos --> DB
    end

    Client -->|HTTP /health & /api/v1/*| Main
    Routes --> TicketSvc & PredSvc & LLMSvc & Repos
    TicketSvc --> Repos
    LLMSvc --> Repos
    PredSvc --> Artifacts
```

---

## 7. Backend Architecture

- **Entrypoint (`src/api/main.py`):** `create_app()` configures FastAPI metadata, OpenAPI tags, CORS middleware (`CORS_ORIGINS` defaulting to `http://localhost:8501` and `http://127.0.0.1:8501`), centralized exception handlers, and `lifespan` startup warmup (`PredictionService.load_models()` + `check_db_connection()`).
- **Concurrency Model:** Route handlers are synchronous Python functions executed on FastAPI/AnyIO's worker threadpool with synchronous SQLAlchemy 2.0 sessions (`get_db()` in `src/database/session.py`), matching `psycopg2-binary`.
- **Service Layer (`src/services/`):**
  - `TicketService`: Ticket intake, `CS-XXXXX` numbering, lifecycle state transitions, immutable audit event appends, sanitized customer lookup, and MTTR analytics.
  - `PredictionService`: Thread-safe singleton loading TF-IDF + Category/Priority models into memory.
  - `RoutingService`: Pure stdlib deterministic department mapping, independent `0.65` confidence gates, and $O(1)$ dual-SLA calculations.
  - `LLMService`: Single-call OpenAI JSON-mode summarization, deterministic `template-fallback`, and `"cached"` DB reuse.

---

## 8. Frontend Architecture

Implemented in `src/ui/` under strict **ADR 0006** isolation:

- **Public Customer Portal (`src/ui/components/customer_portal.py`):** Accessible without staff sign-in; renders **Submit Ticket** (`POST /api/v1/tickets`, no `priority_override`) and **Track Ticket Status** (`POST /api/v1/tickets/status`, neutral `404`, `429` `Retry-After` handling, sanitized SLA countdowns).
- **Staff Console (`src/ui/app.py`, `sidebar.py`):** Staff sign in via sidebar (`AGENT_API_KEY` or `SUPERVISOR_API_KEY` validated against `GET /api/v1/analytics/summary` and stored server-side in `st.session_state`). Authenticated tabs:
  1. **Submit Ticket** (Customer intake + Track Ticket Status sub-tabs)
  2. **Agent Workbench** (`agent_workbench.py` + `workbench_logic.py`): Queue filters, live-SLA sorting over the fetched window (up to 200 tickets), detail inspector, HITL LLM summary/drafting with manual-draft protection, and Agent/Supervisor lifecycle controls.
  3. **Model Benchmarks** (`model_benchmarks.py` + `analytics_logic.py`): Category and Priority 4-model comparison tables, Plotly metric charts, best-model indicators, interactive confusion matrices, and **Refresh Benchmarks** (reloads persisted metrics; retraining is CLI-only).
  4. **Operational Analytics** (`operational_analytics.py` + `analytics_logic.py`): Reuses the KPI header summary on normal reruns (avoiding duplicate API calls), renders Category/Priority/Department/Status distributions, Live SLA Health, and MTTR by Category/Department with **Refresh Analytics**.
- **Future Evolution:** A React/Next.js SPA remains an optional **Planned / Future** consumer of `/api/v1/*`.

---

## 9. Database Architecture

Implemented in `src/database/models.py` and `alembic/versions/0001_initial_initial_schema.py` on **PostgreSQL 16**:

```mermaid
erDiagram
    CUSTOMERS ||--o{ TICKETS : "creates (RESTRICT)"
    TICKETS ||--o{ TICKET_MESSAGES : "contains (RESTRICT)"
    TICKETS ||--o{ TICKET_EVENTS : "audits (RESTRICT)"

    CUSTOMERS {
        int id PK
        varchar name
        varchar email UK
        varchar phone
        timestamptz created_at
    }

    TICKETS {
        int id PK
        varchar ticket_number UK
        int customer_id FK
        varchar subject
        text description
        varchar channel
        varchar predicted_category
        varchar predicted_priority
        varchar priority
        varchar priority_override
        varchar department
        float category_confidence
        float priority_confidence
        bool requires_human_review
        varchar status
        varchar assigned_to
        varchar sla_status
        varchar response_sla_status
        varchar resolution_sla_status
        timestamptz sla_response_deadline
        timestamptz sla_resolution_deadline
        timestamptz first_responded_at
        timestamptz resolved_at
        text llm_summary
        text suggested_response
        timestamptz created_at
        timestamptz updated_at
    }

    TICKET_MESSAGES {
        int id PK
        int ticket_id FK
        varchar sender_type
        text message_body
        timestamptz created_at
    }

    TICKET_EVENTS {
        int id PK
        int ticket_id FK
        varchar event_type
        varchar old_value
        varchar new_value
        varchar triggered_by
        text notes
        timestamptz created_at
    }

    MODEL_EVALUATIONS {
        int id PK
        varchar task_name
        varchar model_name
        float accuracy
        float precision_macro
        float recall_macro
        float f1_macro
        jsonb confusion_matrix
        bool is_best_model
        timestamptz trained_at
    }
```

Key schema characteristics verified in `src/database/models.py`:

- **Integer Autoincrement PKs:** All 5 tables use `Integer` primary keys (no UUID PKs, no `users` table).
- **Foreign-Key Protection:** All foreign keys use `ondelete="RESTRICT"` with `passive_deletes=True` and no ORM delete cascades.
- **Check Constraints & Indexes:** Enforce valid enums (`priority`, `predicted_priority`, `priority_override`, `department`, `status`, `sla_status`, `response_sla_status`, `resolution_sla_status`, `sender_type`, `task_name`), probability bounds `[0.0, 1.0]`, `sla_resolution_deadline >= sla_response_deadline`, unique `(task_name, model_name)` on `model_evaluations`, and composite index `ix_ticket_events_ticket_id_created_at`.
- **Closure Timestamp:** `tickets` does **not** have a `closed_at` column; closure is recorded via `tickets.updated_at` and the `CLOSED` row in `ticket_events`.

---

## 10. Data Flow

1. **Ticket Intake (`POST /api/v1/tickets`):** Validate `TicketCreateRequest` $\rightarrow$ check optional `priority_override` (`SUPERVISOR` only) $\rightarrow$ `PredictionService.predict_and_route()` $\rightarrow$ upsert/lookup `Customer` $\rightarrow$ flush `Ticket` to obtain `id`, assign `CS-{10000 + id}` $\rightarrow$ insert initial `CUSTOMER` `TicketMessage` + `TICKET_CREATED` `TicketEvent` $\rightarrow$ commit and return `TicketDetailResponse` (`201`).
2. **Customer Lookup (`POST /api/v1/tickets/status`):** Rate-limit by IP (`429`) $\rightarrow$ lookup by `ticket_number` $\rightarrow$ constant-time normalized email comparison $\rightarrow$ uniform `404` on miss/mismatch or sanitized `CustomerTicketStatusResponse` (`200`).
3. **Staff Triage & Closure:** Staff query `/api/v1/tickets` (ordered by `sla_resolution_deadline`), inspect `/api/v1/tickets/{id}`, optionally call `/summarize` for HITL draft, then execute `/assign`, `/reply`, `/priority`, `/escalate`, `/resolve`, or `/close`.

---

## 11. API Architecture

All routes under `/health` and `/api/v1`:

| Method | Path | Auth / Role | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Public | DB connectivity + ML model warmup status |
| `POST` | `/api/v1/tickets` | Public (`priority_override` = **Supervisor**) | Create ticket, ML triage, dual SLA setup (`201`) |
| `POST` | `/api/v1/tickets/status` | Public (`429` rate-limited) | Sanitized customer lookup (`404` uniform) |
| `GET` | `/api/v1/tickets` | Staff (`AGENT` \| `SUPERVISOR`) | Paginated queue with filters & live SLA |
| `GET` | `/api/v1/tickets/{ticket_identifier}` | Staff (`AGENT` \| `SUPERVISOR`) | Full ticket detail, messages, events, live SLA |
| `POST` | `/api/v1/tickets/{ticket_identifier}/assign` | **Supervisor** only | Assign active ticket (`TICKET_ASSIGNED`) |
| `POST` | `/api/v1/tickets/{ticket_identifier}/reply` | Staff (`AGENT` \| `SUPERVISOR`) | Post `AGENT` reply; freeze Response SLA on 1st reply |
| `PATCH` | `/api/v1/tickets/{ticket_identifier}/priority` | **Supervisor** only | Manual priority override with SLA freeze safety |
| `POST` | `/api/v1/tickets/{ticket_identifier}/escalate` | Staff (`new_priority` = **Supervisor**) | Escalate active ticket to `ESCALATED` |
| `POST` | `/api/v1/tickets/{ticket_identifier}/resolve` | Staff (`AGENT` \| `SUPERVISOR`) | Resolve active ticket; freeze Resolution SLA |
| `POST` | `/api/v1/tickets/{ticket_identifier}/close` | Staff (`AGENT` \| `SUPERVISOR`) | Close `RESOLVED` ticket (`CLOSED`) |
| `POST` | `/api/v1/tickets/{ticket_identifier}/summarize` | Staff (`AGENT` \| `SUPERVISOR`) | Single-call SLA-aware summary + draft reply |
| `POST` | `/api/v1/ml/predict` | Staff (`AGENT` \| `SUPERVISOR`) | Read-only ML classification & routing preview |
| `GET` | `/api/v1/ml/benchmarks` | Staff (`AGENT` \| `SUPERVISOR`) | Persisted Category & Priority model benchmarks |
| `GET` | `/api/v1/analytics/summary` | Staff (`AGENT` \| `SUPERVISOR`) | Counts, live SLA breakdown, overall/grouped MTTR |

---

## 12. Authentication and Authorization

- **Interim Staff Authentication (`src/api/auth.py`):** `APIKeyHeader(name="X-API-Key", auto_error=False)` validated in constant time (`hmac.compare_digest()`) against `AGENT_API_KEY` and `SUPERVISOR_API_KEY`. Missing/invalid/unconfigured staff keys fail closed with `401 Unauthorized`.
- **RBAC Enforcement:** `require_roles(*allowed_roles)` inspects `ActorContext(role, actor_id, auth_scheme="api_key")` and raises `403 Forbidden` when an `AGENT` attempts a `SUPERVISOR`-only action.
- **Future Design ([ADR 0005](adr/0005-authentication-and-rbac-architecture.md)):** Stateless JWT + `bcrypt` + `users` table (`CUSTOMERS`, `AGENTS`, `MANAGERS`, `ADMINS`) remain **Planned / Future** and can replace `resolve_actor_from_api_key()` without modifying routers or services.

---

## 13. ML Training Architecture

Implemented in `src/ml/train.py` and `src/ml/preprocessing.py`:

- **Dataset:** `data/processed/support_tickets_10k.csv` (10,000 rows; cleaned via `clean_ticket_text(subject, description)`).
- **Split & Leakage Prevention:** Reproducible 80/20 stratified split (`random_state=42`, stratified on `category__priority`); `TfidfVectorizer` (`ngram_range=(1, 2)`, `max_features=5000`, `sublinear_tf=True`) is fit strictly on the 80% training split.
- **Candidate Classifiers (4 per task):** `LogisticRegression`, `MultinomialNB`, `CalibratedLinearSVC` (`LinearSVC` wrapped in `CalibratedClassifierCV`), and `RandomForest`.
- **Selection & Persistence:** Winners for Category (6 classes) and Priority (4 classes) are selected independently via 5-fold Stratified CV Macro-F1 inside the training split, evaluated once on the 20% test split (Accuracy, Macro/Weighted Precision, Recall, F1, Log Loss, Confusion Matrix), and saved to:
  - `saved_models/tfidf_vectorizer.joblib`
  - `saved_models/category_model.joblib`
  - `saved_models/priority_model.joblib`
  - `saved_models/model_metadata.json`
- **Database Seeding:** `python -m src.database.seed` idempotently seeds the 8 `model_evaluations` rows (4 Category + 4 Priority).

---

## 14. ML Inference Architecture

`PredictionService` (`src/services/prediction_service.py`) loads the `.joblib` artifacts once at FastAPI startup (`lifespan`) using thread-safe initialization:

1. Cleans `subject` + `description` (or `text`) via `clean_ticket_text()`.
2. Vectorizes with `tfidf_vectorizer.joblib`.
3. Runs `category_model.joblib` and `priority_model.joblib` `predict_proba()` calls, validating that probability arrays are finite, in `[0.0, 1.0]`, and sum to `1.0` within tolerance.
4. Passes `predicted_category`, `category_confidence`, `predicted_priority`, and `priority_confidence` to `routing_service.route_ticket()`.

---

## 15. Confidence Gates and Fallback Behavior

Implemented in `src/services/routing_service.py`:

```mermaid
flowchart TD
    Pred[ML Predictions + Probabilities] --> CatGate{category_confidence >= 0.65?}
    CatGate -->|Yes| MapDept[Deterministic Map: PAYMENT/REFUND->PAYMENTS, DELIVERY/CANCELLATION->LOGISTICS, ACCOUNT->ACCOUNTS, TECHNICAL->TECHNICAL]
    CatGate -->|No / Missing| DeptFB[Fallback Department: TECHNICAL]
    Pred --> OverCheck{Supervisor priority_override?}
    OverCheck -->|Yes| UseOver[Use priority_override]
    OverCheck -->|No| PrioGate{priority_confidence >= 0.65?}
    PrioGate -->|Yes| UsePred[Use predicted_priority]
    PrioGate -->|No / Missing| PrioFB[Fallback Priority: MEDIUM]
    CatGate & PrioGate -->|Either < 0.65| Review[requires_human_review = True]
```

---

## 16. Ticket Lifecycle Architecture

Implemented in `src/services/ticket_service.py` (`TicketStatus` in `src/database/models.py`):

```mermaid
stateDiagram-v2
    [*] --> OPEN: create_ticket() [TICKET_CREATED]
    OPEN --> ASSIGNED: assign_ticket() [Supervisor]
    OPEN --> IN_PROGRESS: post_agent_reply() [Freezes Response SLA]
    ASSIGNED --> IN_PROGRESS: post_agent_reply() [Freezes Response SLA]
    OPEN --> ESCALATED: escalate_ticket()
    ASSIGNED --> ESCALATED: escalate_ticket()
    IN_PROGRESS --> ESCALATED: escalate_ticket()
    ESCALATED --> ESCALATED: escalate_ticket() [Re-escalation]
    OPEN --> RESOLVED: resolve_ticket() [Freezes Resolution SLA]
    ASSIGNED --> RESOLVED: resolve_ticket() [Freezes Resolution SLA]
    IN_PROGRESS --> RESOLVED: resolve_ticket() [Freezes Resolution SLA]
    ESCALATED --> RESOLVED: resolve_ticket() [Freezes Resolution SLA]
    RESOLVED --> CLOSED: close_ticket() [409 on further mutations]
    CLOSED --> [*]
```

---

## 17. SLA Calculation Architecture

Implemented in `src/services/routing_service.py` (`SLA_POLICY_HOURS`, `calculate_sla_deadlines()`, `evaluate_sla_status()`):

- **Policy Hours:** `CRITICAL` (`1h` / `4h`), `HIGH` (`4h` / `12h`), `MEDIUM` (`12h` / `24h`), `LOW` (`24h` / `48h`).
- **Thresholds:** `elapsed_ratio = elapsed_seconds / total_seconds`:
  - `ON_TRACK`: `elapsed_ratio < 0.75` and `ref_time < deadline`
  - `APPROACHING_DEADLINE`: `0.75 <= elapsed_ratio < 1.0` and `ref_time < deadline`
  - `BREACHED`: `ref_time >= deadline`
- **Freeze Rules:** Response SLA locks `ref_time = first_responded_at`; Resolution SLA locks `ref_time = resolved_at`. Historical breaches remain `BREACHED` permanently after freezing.
- **Override Safety (`_compute_override_deadlines()`):** Recalculates deadlines from `created_at` when priority is overridden while refusing to alter an already-frozen Response SLA outcome or erase an existing Response breach.

---

## 18. Audit Trail Architecture

Per [ADR 0007](adr/0007-audit-trail-and-event-sourcing.md), CSIP uses **State Table (`tickets`) + Application-Managed Append-Only Event Log (`ticket_events`)** (not full event sourcing):

- Every lifecycle mutation appends a `TicketEvent` inside the same SQLAlchemy transaction.
- `TicketEventType` values: `TICKET_CREATED`, `TICKET_ASSIGNED`, `STATUS_CHANGE`, `PRIORITY_OVERRIDE`, `AGENT_REPLY`, `ESCALATED`, `RESOLVED`, `CLOSED`.
- `triggered_by` records `"CUSTOMER"`, `"AGENT"`, or `"SUPERVISOR"`.
- **Immutability Scope:** `TicketEventRepository` exposes only `add_event()` and `list_by_ticket()` (no update/delete methods), and `ondelete="RESTRICT"` + `passive_deletes=True` prevent parent cascade deletion; however, no PostgreSQL triggers or rules exist to block direct `UPDATE`/`DELETE` by a privileged DB session.

---

## 19. LLM Integration

Implemented in `src/services/llm_service.py` (`POST /api/v1/tickets/{ticket_identifier}/summarize`):

- **Single-Call Design:** Sends one JSON-mode OpenAI chat-completions request (`OPENAI_MODEL`, default `gpt-4o-mini`) containing customer name, category, priority, ticket text, and SLA target/deadline context.
- **Safety & Fallback:** Never uses autonomous agents; validates that suggested replies do not make conflicting SLA promises; falls back deterministically to `template-fallback` when `OPENAI_API_KEY` is blank or an API call fails; reuses persisted `llm_summary` and `suggested_response` (`source="cached"`, `model_used="cached-draft"`) unless `force_regenerate=true`.
- **HITL UI Guard:** `agent_workbench.py` displays the urgency banner, summary, action, and editable draft, requiring explicit agent confirmation and protecting manual edits.

---

## 20. Error Handling

Centralized in `src/api/exceptions.py`:

- `AuthenticationError` $\rightarrow$ `401 Unauthorized`
- `AuthorizationError` $\rightarrow$ `403 Forbidden`
- `TicketNotFoundError` $\rightarrow$ `404 Not Found` (uniformly returned for missing ticket or email mismatch on `/tickets/status`)
- `InvalidStateTransitionError` $\rightarrow$ `409 Conflict`
- `InvalidPredictionInputError` / Pydantic validation errors $\rightarrow$ `422 Unprocessable Content`
- `RateLimitExceededError` $\rightarrow$ `429 Too Many Requests` (with `Retry-After` header)

---

## 21. Testing Architecture

- **Framework:** Python standard-library `unittest` across 22 test modules in `tests/`.
- **Coverage Layers:**
  - Core config, schemas, routing/SLA math, ML prediction service, LLM service (`test_config.py`, `test_schemas.py`, `test_routing_service.py`, `test_prediction_service.py`, `test_llm_service.py`).
  - Database models, session, migrations/seed, repository, and service lifecycle (`test_database_models.py`, `test_database_session.py`, `test_database_migrations_and_seed.py`, `test_database_repository.py`, `test_ticket_service.py`).
  - API auth, route contracts, and live PostgreSQL 16 E2E (`test_api_auth.py`, `test_api_routes.py`, `test_api_e2e_postgres.py`).
  - Streamlit UI (`AppTest`, `httpx.MockTransport`, pure logic, and ADR 0006 clean-subprocess import isolation across `tests/test_ui_*.py`).

---

## 22. Security Considerations

- Constant-time secret and email matching via `hmac.compare_digest()`.
- Fail-closed staff authentication (`401`) and server-enforced RBAC (`403`).
- Sanitized public status lookup (`CustomerTicketStatusResponse`) excluding PII, internal ML scores, messages, audit events, and LLM drafts, backed by uniform `404` anti-enumeration and sliding-window `429` throttling.
- Server-side `st.session_state` storage of UI staff keys; cleared on sign-out.
- Strict Pydantic `extra="forbid"` input validation and `ondelete="RESTRICT"` DB integrity.

---

## 23. Performance Considerations

- ML artifacts are warmed once at FastAPI startup (`lifespan`) and reused in memory (`inference_latency_ms` reported per prediction; sub-50 ms is an architectural design target).
- Dynamic SLA evaluation runs in $O(1)$ per ticket without broker/polling overhead.
- Composite index `ix_ticket_events_ticket_id_created_at` and indexes on `ticket_number`, `status`, `priority`, `department`, `sla_status`, `sla_resolution_deadline`, and `requires_human_review` support fast queue lookups.

---

## 24. Deployment / Runtime Architecture

- **Database:** PostgreSQL 16 container (`customer_support_pg16` on `localhost:5432`, DB `support_intelligence`), initialized via `alembic upgrade head` and `python -m src.database.seed`.
- **Backend Server:** `.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000`.
- **Frontend Server:** `.\.venv\Scripts\python.exe -m streamlit run src/ui/app.py` (default `:8501`), connecting to `API_BASE_URL` (`http://127.0.0.1:8000`).

---

## 25. Known Limitations

1. Interim shared `AGENT_API_KEY` / `SUPERVISOR_API_KEY` (no per-user identities or JWT yet).
2. In-memory sliding-window rate limiter on `/api/v1/tickets/status` (`10` req / `60s` per IP) is per-process and non-persistent across restarts/workers.
3. No `closed_at` DB column on `tickets` (closure recorded via `updated_at` and `CLOSED` audit event).
4. Cached LLM summaries return `source="cached"` / `model_used="cached-draft"` without original model provenance.
5. Workbench live-SLA sorting operates on the fetched window (up to 200 tickets).

---

## 26. Future Architecture Improvements

1. Implement **ADR 0005** full user accounts, `bcrypt`, and JWT Bearer auth.
2. Externalize customer-lookup rate limiting to Redis / API gateway for multi-worker deployments.
3. Add optional **ADR 0003** async webhook workers (Celery/Redis) for outbound breach alerts if ticket volume scales significantly.
4. Add an Alembic migration for an explicit `closed_at` column if reporting requires it separately from `updated_at`.
5. Optional **ADR 0006** `frontend-react/` SPA consuming `/api/v1/*`.

---

## 27. ADR References

- [ADR 0001 — Backend Framework Selection](adr/0001-backend-framework-selection.md)
- [ADR 0002 — Relational Database and ORM](adr/0002-relational-database-and-orm.md)
- [ADR 0003 — Asynchronous Task Processing and SLA Engine](adr/0003-asynchronous-task-processing-and-sla-engine.md)
- [ADR 0004 — Two-Tier ML and LLM Strategy](adr/0004-two-tier-ml-and-llm-strategy.md)
- [ADR 0005 — Authentication and RBAC Architecture](adr/0005-authentication-and-rbac-architecture.md)
- [ADR 0006 — Frontend Architecture Evolution](adr/0006-frontend-architecture-evolution.md)
- [ADR 0007 — Audit Trail and Event Sourcing](adr/0007-audit-trail-and-event-sourcing.md)

---

## 28. Requirement Traceability to BRD

| SAD Section | BRD Requirement IDs | Implementation Modules |
| :--- | :--- | :--- |
| §7, §11 Backend & API | `BR-001`–`BR-008`, `NFR-001` | `src/api/main.py`, `src/api/routes/` |
| §8 Frontend | `BR-009`–`BR-010`, `NFR-003` | `src/ui/app.py`, `src/ui/components/` |
| §9 Database | `NFR-002` | `src/database/models.py`, `alembic/` |
| §12 Auth & RBAC | `BR-050`–`BR-053`, `NFR-006` | `src/api/auth.py`, `src/api/dependencies.py` |
| §13–§15 ML & Routing | `BR-030`–`BR-034`, `NFR-004` | `src/ml/train.py`, `src/services/prediction_service.py`, `src/services/routing_service.py` |
| §16–§18 Lifecycle, SLA & Audit | `BR-020`–`BR-026`, `BR-040`–`BR-042`, `BR-060`–`BR-061` | `src/services/ticket_service.py`, `src/services/routing_service.py` |
| §19 LLM Integration | `BR-070`–`BR-072` | `src/services/llm_service.py` |
| §21 Testing | `NFR-005` | `tests/test_*.py` |

---
*End of System Architecture Document v3.0.0.*
