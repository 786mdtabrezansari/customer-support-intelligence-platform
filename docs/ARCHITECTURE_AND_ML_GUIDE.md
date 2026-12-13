# Customer Support Intelligence Platform — Architecture & Machine Learning Guide

**Document Version:** 1.0.0  
**Target Audience:** Technical Interviewers, Backend & ML Engineers, Maintainers, Project Reviewers  
**Cross-References:** [BRD.md](BRD.md) | [SAD.md](SAD.md) | [ADR Index](adr/README.md)

---

## 1. Document Overview

- **Purpose:** Provide an end-to-end technical deep dive into the actual implemented architecture, data model, ML training and inference pipelines, independent two-gate routing, $O(1)$ dual-SLA engine, application-managed append-only audit trail, single-call HITL LLM assistant, security boundaries, and decoupled Streamlit frontend of the **Customer Support Intelligence Platform (CSIP)**.
- **Relationship with Project Docs:** Complements [BRD.md](BRD.md) (business requirements `BR-001`–`BR-072`, `NFR-001`–`NFR-006`), [SAD.md](SAD.md) (system specification), and [ADRs 0001–0007](adr/README.md) (architectural rationale and implementation alignment).
- **Implementation Status & Limitations:** Every active component described here is verified in `src/`, `tests/`, `alembic/`, and `saved_models/`. Planned/future options (JWT/`bcrypt`, Redis/Celery webhooks, React SPA, `closed_at` column) are explicitly labeled as future scope.

---

## 2. System Architecture Overview

CSIP is structured into three decoupled tiers:

1. **Presentation Tier (`src/ui/`):** A Streamlit web app (`:8501`) with a **Public Customer Portal** (unauthenticated ticket submission and sanitized status tracking) and an authenticated **Staff Console** (`AGENT` and `SUPERVISOR` views: KPI Header, Agent Workbench, Model Benchmarks, Operational Analytics). Under **ADR 0006**, the UI communicates exclusively with FastAPI over HTTP JSON via `SupportAPIClient` (`httpx`) and never imports `src.database`, `src.services`, or `src.ml`.
2. **Application & Intelligence Tier (`src/api/`, `src/services/`, `src/ml/`):** A FastAPI ASGI service (`:8000`) providing REST endpoints (`/health`, `/api/v1/*`), constant-time `X-API-Key` authentication & RBAC, Pydantic v2 validation, in-memory ML inference (`PredictionService`), deterministic two-gate routing & $O(1)$ dual-SLA calculation (`RoutingService`), ticket lifecycle orchestration (`TicketService`), and single-call SLA-aware summarization (`LLMService`).
3. **Persistence & Artifact Tier (`src/database/`, `alembic/`, `saved_models/`):** PostgreSQL 16 (`customer_support_pg16`) managed via SQLAlchemy 2.0-style declarative ORM (`sqlalchemy==2.1.9`) and Alembic (`0001_initial_initial_schema.py`), plus serialized Scikit-learn/Joblib artifacts in `saved_models/`.

---

## 3. Technology Stack

| Layer | Technology | Declared (`requirements.txt`) | Installed (`.venv`) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Runtime** | Python | — | `3.11.9` | **Active** |
| **Web API** | `fastapi` / `uvicorn[standard]` | `0.165.0` / `0.55.0` | `0.165.0` / `0.55.0` | **Active** |
| **Validation** | `pydantic` | Transitive (not separately pinned) | `2.14.4` | **Active** |
| **Config** | `pydantic-settings` | `2.16.3` | `2.16.3` | **Active** |
| **Database & ORM** | PostgreSQL 16 / `sqlalchemy` / `psycopg2-binary` / `alembic` | `2.1.9` / `2.9.13` / `1.20.1` | `2.1.9` / `2.9.13` / `1.20.1` | **Active** (SQLAlchemy 2.0-style API) |
| **ML & Data** | `scikit-learn` / `pandas` / `numpy` / `scipy` / `joblib` | `1.9.1` / `3.1.1` / `2.4.6` / `1.17.1` / `1.6.0` | `1.9.1` / `3.1.1` / `2.4.6` / `1.17.1` / `1.6.0` | **Active** |
| **HTTP Client** | `httpx` | `0.29.0` | `0.29.0` | **Active** (OpenAI REST + UI client) |
| **Frontend & Charts** | `streamlit` / `plotly` | `1.68.0` / `7.2.0` | `1.68.0` / `7.2.0` | **Active** |
| **Notebooks** | `matplotlib`, `seaborn`, `ipykernel`, `nbformat`, `nbclient` | Pinned | Installed | **Offline Notebooks Only** |
| **Testing** | Python `unittest` | Stdlib (`3.11.9`) | Stdlib (`3.11.9`) | **Active** (`pytest` not used) |
| **Future Options** | JWT/`bcrypt`, Celery/Redis, React/Next.js | Not installed | Not installed | **Planned / Future** |

---

## 4. High-Level System Architecture Diagram

```mermaid
flowchart TD
    subgraph Frontend["Streamlit Frontend (:8501) — ADR 0006 REST-Only"]
        CustPortal[Public Customer Portal\nSubmit Ticket & Track Status]
        StaffUI[Staff Console\nKPI Header, Workbench, Benchmarks, Analytics]
        APIClient[SupportAPIClient\nhttpx JSON Client]
        CustPortal --> APIClient
        StaffUI --> APIClient
    end

    subgraph Gateway["FastAPI Backend (:8000)"]
        Main[create_app & lifespan\nsrc/api/main.py]
        Auth[X-API-Key Auth & RBAC\nActorContext + require_roles]
        Limiter[SlidingWindowRateLimiter\n10 req / 60s on /tickets/status]
        Routers[Routers: health, tickets, ml, llm, analytics]
        Main --> Routers
        Routers --> Auth & Limiter
    end

    subgraph Domain["Services & ML Layer"]
        TicketSvc[TicketService\nLifecycle, Lookup, MTTR]
        PredSvc[PredictionService\nThread-Safe In-Memory ML]
        RouteSvc[RoutingService\n0.65 Gates + O1 Dual SLA]
        LLMSvc[LLMService\nSingle-Call + Fallback + Cache]
        TicketSvc --> PredSvc & RouteSvc
        PredSvc --> RouteSvc
    end

    subgraph Storage["Persistence & Artifacts"]
        PG[(PostgreSQL 16\ncustomers, tickets, ticket_messages,\nticket_events, model_evaluations)]
        Models[(saved_models/\ntfidf, category, priority, metadata)]
        OpenAI[OpenAI Chat Completions API\nOptional]
    end

    APIClient -->|HTTP /health & /api/v1/*| Main
    Routers --> TicketSvc & PredSvc & LLMSvc
    TicketSvc --> PG
    LLMSvc --> PG
    LLMSvc -.->|HTTPS JSON| OpenAI
    PredSvc --> Models
```

---

## 5. Backend Architecture

- **Application Factory (`src/api/main.py`):** `create_app()` builds the FastAPI app, registers CORS middleware (`CORS_ORIGINS`), wires centralized exception handlers (`src/api/exceptions.py`), and runs `lifespan` startup warmup (`PredictionService.load_models()` and `check_db_connection()`).
- **Routers (`src/api/routes/`):**
  - `health.py`: `GET /health`
  - `tickets.py`: `POST /api/v1/tickets`, `POST /api/v1/tickets/status`, `GET /api/v1/tickets`, `GET /api/v1/tickets/{ticket_identifier}`, `/assign`, `/reply`, `/priority`, `/escalate`, `/resolve`, `/close`
  - `ml.py`: `POST /api/v1/ml/predict`, `GET /api/v1/ml/benchmarks`
  - `llm.py`: `POST /api/v1/tickets/{ticket_identifier}/summarize`
  - `analytics.py`: `GET /api/v1/analytics/summary`
- **Dependencies & Auth (`src/api/dependencies.py`, `src/api/auth.py`):** FastAPI `Depends()` injects `Settings`, `PredictionService`, `TicketService`, `LLMService`, `ModelEvaluationRepository`, `get_db()`, `SlidingWindowRateLimiter`, and `ActorContext` / `require_roles()`.
- **Synchronous Execution:** Route handlers are synchronous and run in FastAPI's worker threadpool using synchronous SQLAlchemy sessions over `psycopg2-binary` (`src/database/session.py`).
- **Validation & Error Mapping (`src/schemas/`, `src/api/exceptions.py`):** Pydantic v2 schemas (`extra="forbid"`, `str_strip_whitespace=True`) validate inputs; domain exceptions map cleanly to `401`, `403`, `404`, `409`, `422`, and `429`.

---

## 6. Database Architecture

Defined in `src/database/models.py` and `alembic/versions/0001_initial_initial_schema.py`:

- **Five Tables:** `customers`, `tickets`, `ticket_messages`, `ticket_events`, `model_evaluations`.
- **Primary Keys & Users:** All 5 tables use **integer autoincrement primary keys (`Integer`)**. There are no UUID primary keys and no `users` table (`tickets.assigned_to` and `ticket_events.triggered_by` are nullable `String` columns).
- **Referential Integrity:** All foreign keys (`tickets.customer_id -> customers.id`, `ticket_messages.ticket_id -> tickets.id`, `ticket_events.ticket_id -> tickets.id`) use `ondelete="RESTRICT"` with `passive_deletes=True` and no ORM delete cascades.
- **Ticket Closure Representation:** `tickets` does **not** have a `closed_at` column. Closure updates `tickets.status = 'CLOSED'` and `tickets.updated_at`, and appends a `CLOSED` row in `ticket_events` (`TicketDetailResponse.closed_at` remains `null`).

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

---

## 7. Ticket Processing Architecture

Exact creation and lifecycle sequence in `src/api/routes/tickets.py` and `src/services/ticket_service.py`:

```mermaid
flowchart TD
    Req[POST /api/v1/tickets] --> Val[Pydantic TicketCreateRequest\nclean_ticket_text rejects punctuation-only]
    Val --> AuthCheck{priority_override != None?}
    AuthCheck -->|Yes & Not SUPERVISOR| Err403[HTTP 403 AuthorizationError]
    AuthCheck -->|No or SUPERVISOR| ML[PredictionService.predict_and_route\nTF-IDF + Category & Priority Models]
    ML --> Gates[RoutingService.route_ticket\n0.65 Independent Gates + Dual SLA Deadlines]
    Gates --> Cust[CustomerRepository.get_or_create]
    Cust --> Flush[Insert Ticket + flush for id\nAssign CS-10000+id]
    Flush --> Msg[Insert initial CUSTOMER TicketMessage]
    Msg --> Ev1[Append TICKET_CREATED TicketEvent\n+ optional PRIORITY_OVERRIDE event]
    Ev1 --> Commit[Commit ACID Transaction -> 201 Created]
    Commit --> Staff[Staff Console: /assign, /reply, /priority,\n/escalate, /resolve, /close]
```

---

## 8. Machine Learning Overview

ML automates initial ticket triage on two independent supervised multiclass tasks:

1. **Category Classification (6 classes):** `ACCOUNT`, `CANCELLATION`, `DELIVERY`, `PAYMENT`, `REFUND`, `TECHNICAL`.
2. **Priority Prediction (4 classes):** `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`.

**Scope Exclusion:** Sentiment analysis is **excluded** from the final platform scope across ML training, inference, database schema, API contracts, and UI.

---

## 9. Dataset and Preprocessing

Verified in `src/ml/train.py`, `src/ml/preprocessing.py`, and `saved_models/model_metadata.json`:

- **Dataset:** `data/processed/support_tickets_10k.csv` (`10,000` raw rows, `10,000` clean rows, `0` dropped rows).
- **Inputs & Targets:** `subject` + `description` combined via `clean_ticket_text(subject, description)`; targets `category` and `priority` stripped and uppercased.
- **Deterministic Text Cleaning (`clean_text()`):**
  - Replaces order/transaction IDs and currency figures with canonical tokens (`order_id_token`, `txn_id_token`, `currency_amount`).
  - Expands common shorthand (`pls`/`plz` $\rightarrow$ `please`, `txn` $\rightarrow$ `transaction`, `acct` $\rightarrow$ `account`, `cant` $\rightarrow$ `cannot`, `im` $\rightarrow$ `i am`, `msg` $\rightarrow$ `message`, `asap` $\rightarrow$ `as soon as possible`).
  - Lowercases, replaces punctuation with spaces, and collapses whitespace.
- **Train/Test Split & Leakage Prevention:** Single reproducible `80/20` stratified split (`train_rows=8000`, `test_rows=2000`, `random_state=42`) stratified on `category__priority`. `TfidfVectorizer` is fit **strictly on the 80% training split** (`X_train_vec`) and applied to `X_test_vec`.

---

## 10. Feature Engineering

Configured in `src/ml/train.py` and recorded in `saved_models/model_metadata.json`:

- `TfidfVectorizer`:
  - `ngram_range`: `(1, 2)` (unigrams and bigrams)
  - `max_features`: `5000` (`vocabulary_size=5000`)
  - `sublinear_tf`: `true`
- **No Train-Serving Skew:** Both training (`src/ml/train.py`) and live inference (`src/services/prediction_service.py`) call the exact same `clean_ticket_text()` function from `src/ml/preprocessing.py` and transform using the serialized `tfidf_vectorizer.joblib`.

---

## 11. Model Training and Benchmarking

```mermaid
flowchart LR
    CSV[support_tickets_10k.csv\n10,000 rows] --> Clean[clean_ticket_text]
    Clean --> Split[Stratified 80/20 Split\non category__priority, seed=42]
    Split -->|80% Train| TFIDF[Fit TfidfVectorizer\n1-2 ngrams, max 5000]
    TFIDF --> CV[5-Fold Stratified CV\nMacro-F1 Selection]
    CV --> Models[4 Candidates:\nLogisticRegression, MultinomialNB,\nCalibratedLinearSVC, RandomForest]
    Split -->|20% Untouched Test| Eval[Single Test Evaluation\n+ Confusion Matrices]
    Models --> Eval
    Eval --> Save[Save Winning Artifacts\n& model_metadata.json]
```

- **Candidate Classifiers (4 per task):**
  1. `LogisticRegression` (`max_iter=1000`, `random_state=42`)
  2. `MultinomialNB` (`alpha=0.5`)
  3. `CalibratedLinearSVC` (`CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=2000, dual="auto"), method="sigmoid", cv=3)`)
  4. `RandomForest` (`n_estimators=200`, `max_depth=40`, `n_jobs=-1`, `random_state=42`)
- **Selection Criterion:** Winning model per task is selected strictly by `max(cv_scores)` on 5-fold Stratified CV **Macro-F1** inside the 80% training split (with Python `max()` insertion-order tie-breaking from `build_candidate_models()`, i.e., `LogisticRegression` first; held-out test-set metrics and `log_loss` never participate in model selection), then persisted via `joblib` and seeded into `model_evaluations` via `python -m src.database.seed`.

---

## 12. Model Evaluation

Verified from `saved_models/model_metadata.json` (`training_date`: `2026-11-30T14:24:00.406704+00:00`):

- **Metrics Computed:** `cv_f1_macro`, `accuracy`, `precision_macro`, `recall_macro`, `f1_macro`, `precision_weighted`, `recall_weighted`, `f1_weighted`, `log_loss`, and class-labeled `confusion_matrix`.
- **Why Macro-F1:** In multiclass support triage where classes (e.g., `CRITICAL` vs. `MEDIUM`) are imbalanced, Macro-F1 weights every class equally so minority urgent classes cannot be masked by majority-class accuracy.
- **Persisted Metadata Results (`2,000`-row held-out test split):**
  - **Category (`selected_category_model`: `LogisticRegression`):** All 4 candidates achieved `1.0` test `accuracy` and `1.0` `f1_macro` (`LogisticRegression` `log_loss=0.058328`, `CalibratedLinearSVC` `log_loss=0.002308`).
  - **Priority (`selected_priority_model`: `LogisticRegression`):** `LogisticRegression`, `MultinomialNB`, and `CalibratedLinearSVC` achieved `cv_f1_macro=0.956168` (`MultinomialNB` `0.956002`), test `accuracy=0.96`, `f1_macro=0.960343`; `RandomForest` achieved `accuracy=0.958`, `f1_macro=0.958272`. *(These reflect the current `support_tickets_10k.csv` artifacts in `saved_models/`.)*

---

## 13. Model Artifacts

Verified files in `saved_models/`:

1. `tfidf_vectorizer.joblib` — fitted `TfidfVectorizer` (`5000` features).
2. `category_model.joblib` — winning Category classifier (`LogisticRegression`).
3. `priority_model.joblib` — winning Priority classifier (`LogisticRegression`).
4. `model_metadata.json` — split stats, class labels, selected model names, and full 4-model benchmark metrics + confusion matrices.

`PredictionService.load_models()` warms these artifacts once into memory during FastAPI `lifespan` startup using a threading lock.

---

## 14. ML Inference Architecture

```mermaid
flowchart TD
    In[Raw Subject + Description] --> Prep[clean_ticket_text]
    Prep --> Vec[tfidf_vectorizer.joblib.transform]
    Vec --> Cat[category_model.predict_proba]
    Vec --> Prio[priority_model.predict_proba]
    Cat --> CatGate{category_confidence >= 0.65?}
    CatGate -->|Yes| DeptMap[CATEGORY_DEPARTMENT_MAP]
    CatGate -->|No| TechFB[Department = TECHNICAL]
    Prio --> Over{priority_override?}
    Over -->|Yes| OverVal[Use priority_override]
    Over -->|No| PrioGate{priority_confidence >= 0.65?}
    PrioGate -->|Yes| PredVal[Use predicted_priority]
    PrioGate -->|No| MedFB[Priority = MEDIUM]
    CatGate & PrioGate -->|Either < 0.65| HR[requires_human_review = True]
```

`PredictionService` validates that probability arrays are finite, within `[0.0, 1.0]`, and sum to `1.0` (`±1e-4`), then delegates to `routing_service.route_ticket()`.

---

## 15. Confidence Gate and Fallback Strategy

Implemented in `src/services/routing_service.py` (`DEFAULT_CONFIDENCE_THRESHOLD = 0.65`):

- **Independent Gates & Override Behavior:** `assign_department()` checks **only** `category_confidence >= 0.65`; `assign_priority()` checks `priority_override` first (bypassing the priority gate when a Supervisor supplies a valid override) and otherwise checks **only** `priority_confidence >= 0.65`. Keeping the two gates independent ensures a borderline Category prediction (e.g., `0.64`) does not wrongly suppress a high-confidence `CRITICAL` Priority prediction (e.g., `0.81`).
- **`requires_human_review` Calculation:** `should_require_human_review()` returns `True` whenever **either** `category_confidence` or `priority_confidence` is missing (`None`) or `< 0.65`, regardless of whether `priority_override` was provided.
- **Four Outcomes:**
  1. Both `>= 0.65`: Deterministic department mapping + predicted priority; `requires_human_review=False`.
  2. Category `< 0.65`, Priority `>= 0.65`: Department falls back to **`TECHNICAL`**; predicted priority preserved; `requires_human_review=True`.
  3. Category `>= 0.65`, Priority `< 0.65`: Mapped department preserved; priority falls back to **`MEDIUM`** (unless Supervisor override); `requires_human_review=True`.
  4. Both `< 0.65`: Department **`TECHNICAL`**, priority **`MEDIUM`**, `requires_human_review=True`.

---

## 16. Routing and SLA Architecture

- **Category-to-Department Mapping (`CATEGORY_DEPARTMENT_MAP`):**
  - `PAYMENT`, `REFUND` $\rightarrow$ `PAYMENTS`
  - `DELIVERY`, `CANCELLATION` $\rightarrow$ `LOGISTICS`
  - `ACCOUNT` $\rightarrow$ `ACCOUNTS`
  - `TECHNICAL` $\rightarrow$ `TECHNICAL`
- **Dual SLA Policy (`SLA_POLICY_HOURS`):**

| Priority | Response SLA | Resolution SLA |
| --- | ---: | ---: |
| `CRITICAL` | 1 hour | 4 hours |
| `HIGH` | 4 hours | 12 hours |
| `MEDIUM` | 12 hours | 24 hours |
| `LOW` | 24 hours | 48 hours |

- **Query-Driven $O(1)$ Calculation:** Computed synchronously on query (no Celery/Redis) using `APPROACHING_SLA_RATIO = 0.75`: `ON_TRACK` (`< 0.75`), `APPROACHING_DEADLINE` (`0.75` to `< 1.0`), `BREACHED` (`reference_time >= deadline`).
- **Freeze & Override Safety:** Response SLA freezes at `first_responded_at`; Resolution SLA freezes at `resolved_at`. Priority overrides (`_compute_override_deadlines()`) recalculate deadlines from `created_at` while refusing to alter an already-frozen Response SLA outcome or erase an existing breach.

---

## 17. Ticket Lifecycle and Audit Trail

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

- **Transition & Terminal Protection (`409 Conflict`):** `assign_ticket()` (Supervisor-only) transitions `OPEN -> ASSIGNED` and updates `assigned_to` without changing status when already `ASSIGNED`/`IN_PROGRESS`/`ESCALATED`; `post_agent_reply()` (Staff) transitions `OPEN`/`ASSIGNED -> IN_PROGRESS` and freezes Response SLA on first reply; `resolve_ticket()` (Staff) transitions any active state to `RESOLVED` and freezes Resolution SLA; `close_ticket()` (Staff: `AGENT` or `SUPERVISOR`) requires `RESOLVED` and transitions to `CLOSED`. Once `CLOSED`, all lifecycle mutations raise `InvalidStateTransitionError` (`409`).
- **Audit Trail Enforcement:** CSIP uses an **application-managed append-only audit trail, without database-level protection against privileged direct modifications**. `TicketEventRepository` provides only `add_event()` and `list_by_ticket()` (no update/delete methods), and `ondelete="RESTRICT"` blocks parent cascade deletion of tickets, while neither SQLAlchemy ORM hooks nor PostgreSQL triggers block direct `UPDATE`/`DELETE` SQL.

---

## 18. LLM Integration

Implemented in `src/services/llm_service.py` (`POST /api/v1/tickets/{ticket_identifier}/summarize`):

- **Single-Call Architecture:** Makes one JSON-mode OpenAI chat-completions request (`OPENAI_MODEL`, default `gpt-4o-mini`) via `httpx`—no autonomous agents or multi-step loops.
- **Output:** Returns `summary` (2-sentence summary), `urgency_banner` (SLA-aware banner), `suggested_action`, `suggested_reply` (constrained not to contradict SLA targets), `source`, and `model_used`.
- **Fallback & Caching:** Uses deterministic `template-fallback` when `OPENAI_API_KEY` is blank or an API call fails; reuses persisted `llm_summary`/`suggested_response` (`source="cached"`, `model_used="cached-draft"`) unless `force_regenerate=true`.
- **HITL Safety:** Never auto-sends replies; `agent_workbench.py` requires explicit human review/confirmation and protects manual edits.

---

## 19. Authentication and Security

- **Staff Auth (`src/api/auth.py`):** `X-API-Key` header validated in constant time (`hmac.compare_digest()`) against `AGENT_API_KEY` and `SUPERVISOR_API_KEY`, resolving `ActorContext` behind `require_roles()`. Missing/invalid/unconfigured keys fail closed (`401`).
- **Supervisor-Only Operations (`403` for `AGENT`):** `priority_override` on `POST /tickets`, `POST /assign`, `PATCH /priority`, and `new_priority` on `POST /escalate`.
- **Public Lookup Controls (`POST /api/v1/tickets/status`):** Requires `{ticket_number, customer_email}`, compares normalized emails via `hmac.compare_digest()`, returns uniform `404` on miss/mismatch, omits all internal ML/PII/message/LLM fields, and enforces a per-process `SlidingWindowRateLimiter` (`10` requests / `60s` per IP, `429` + `Retry-After`).
- **Future Scope:** Per-user `users` table, `bcrypt`, and JWT Bearer auth (**ADR 0005**).

---

## 20. Frontend Architecture

Implemented in `src/ui/` (`app.py`, `api_client.py`, `state.py`, `components/`):

- **Customer Portal (`customer_portal.py`):** Public **Submit Ticket** and **Track Ticket Status** (never sends `X-API-Key` or `priority_override`).
- **Staff Console:** Sidebar sign-in validates the API key via `GET /api/v1/analytics/summary` and stores it server-side in `st.session_state`; sign-out clears staff state and cached views. Includes `kpi_header.py`, `agent_workbench.py` + `workbench_logic.py`, `model_benchmarks.py` + `analytics_logic.py`, and `operational_analytics.py`.
- **Future Scope:** React / Next.js SPA (**ADR 0006**).

---

## 21. Testing Strategy

- **Runner:** Python standard-library `unittest` across 22 modules in `tests/test_*.py`.
- **Layers Covered:** Config/schemas (`test_config.py`, `test_schemas.py`), routing/SLA (`test_routing_service.py`), ML inference (`test_prediction_service.py`), LLM fallback/cache (`test_llm_service.py`), DB models/session/migrations/seed/repo/service (`test_database_*.py`, `test_ticket_service.py`), API auth/routes/PG16 E2E (`test_api_auth.py`, `test_api_routes.py`, `test_api_e2e_postgres.py`), and Streamlit UI (`AppTest`, `httpx.MockTransport`, pure logic, and ADR 0006 clean-subprocess import isolation in `tests/test_ui_*.py`).

---

## 22. Performance and Limitations

- **Sync Execution:** FastAPI handlers run synchronously on worker threads over `psycopg2-binary`.
- **Performance Targets:** Sub-50 ms in-memory ML inference is a design target (`inference_latency_ms` is instrumented per prediction); no formal load-test benchmark has been published.
- **Key Limitations:** Interim shared API keys; per-process in-memory rate limiter (resets on restart); no `closed_at` DB column; cached LLM hits return `"cached-draft"` without original model provenance; workbench live-SLA sort operates over the fetched window (up to 200 tickets).

---

## 23. Future Improvements (Planned / Not Implemented)

- JWT + `bcrypt` per-user auth and `users` table (**ADR 0005**).
- Distributed Redis/gateway rate limiting for multi-worker deployments.
- Optional Celery/Redis outbound SLA breach webhook workers (**ADR 0003**).
- PostgreSQL `BEFORE UPDATE OR DELETE` trigger on `ticket_events` if DB-level immutability against privileged SQL is required.
- Optional `closed_at` migration, automated ML retraining pipeline, and React/Next.js SPA (**ADR 0006**).

---

## 24. Source Code Reference Map

| Component | File Path | Responsibility |
| :--- | :--- | :--- |
| Config | `src/core/config.py` | Pydantic Settings & `.env` validation |
| API Entrypoint | `src/api/main.py` | FastAPI `create_app()`, `lifespan`, CORS |
| Auth & RBAC | `src/api/auth.py` | `X-API-Key`, `ActorContext`, `require_roles()` |
| Dependencies & Limiter | `src/api/dependencies.py` | DI providers & `SlidingWindowRateLimiter` |
| Error Handling | `src/api/exceptions.py` | `401`/`403`/`404`/`409`/`422`/`429` handlers |
| API Routers | `src/api/routes/{health,tickets,ml,llm,analytics}.py` | REST endpoints |
| Schemas | `src/schemas/{ticket,ml,llm}.py` | Pydantic v2 request/response contracts |
| DB Models & Session | `src/database/{models,session,repository,seed}.py` | 5 ORM tables, pooling, repos, benchmark seed |
| Migrations | `alembic/versions/0001_initial_initial_schema.py` | Initial PostgreSQL 16 schema |
| ML Preprocessing & Train | `src/ml/{preprocessing,train}.py` | Text cleaning, TF-IDF, 4-model CV & export |
| ML Inference | `src/services/prediction_service.py` | Thread-safe `.joblib` serving |
| Routing & Dual SLA | `src/services/routing_service.py` | `0.65` gates, department map, $O(1)$ SLA |
| Ticket Lifecycle | `src/services/ticket_service.py` | Transitions, audit events, lookup, MTTR |
| LLM Assistant | `src/services/llm_service.py` | Single-call OpenAI, fallback, cache |
| Streamlit UI | `src/ui/{app,api_client,state}.py` & `src/ui/components/*.py` | Customer Portal & Staff Console |

---

## 25. ADR References

- [ADR 0001 — Backend Framework Selection](adr/0001-backend-framework-selection.md)
- [ADR 0002 — Relational Database and ORM](adr/0002-relational-database-and-orm.md)
- [ADR 0003 — Asynchronous Task Processing and SLA Engine](adr/0003-asynchronous-task-processing-and-sla-engine.md)
- [ADR 0004 — Two-Tier ML and LLM Strategy](adr/0004-two-tier-ml-and-llm-strategy.md)
- [ADR 0005 — Authentication and RBAC Architecture](adr/0005-authentication-and-rbac-architecture.md)
- [ADR 0006 — Frontend Architecture Evolution](adr/0006-frontend-architecture-evolution.md)
- [ADR 0007 — Audit Trail and Event Sourcing](adr/0007-audit-trail-and-event-sourcing.md)

---
*End of Architecture & Machine Learning Guide v1.0.0.*
