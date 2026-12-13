# Customer Support Intelligence Platform — Implementation-Based Interview Preparation Guide

**Document Version:** 1.0.0  
**Purpose:** Source-backed technical interview preparation guide covering architecture, Python/FastAPI backend, PostgreSQL 16 database design, Scikit-learn ML pipeline, confidence-gated routing, $O(1)$ dual-SLA engine, HITL LLM drafting, and decoupled Streamlit UI.

---

## Table of Contents

- [1. Project Overview and Introduction](#1-project-overview-and-introduction)
- [2. Business Problem and Requirements](#2-business-problem-and-requirements)
- [3. Complete System Architecture](#3-complete-system-architecture)
- [4. End-to-End Ticket Processing Workflow](#4-end-to-end-ticket-processing-workflow)
- [5. Machine Learning Pipeline](#5-machine-learning-pipeline)
- [6. Confidence Gates and Fallback Mechanism](#6-confidence-gates-and-fallback-mechanism)
- [7. Database Design and PostgreSQL](#7-database-design-and-postgresql)
- [8. FastAPI and REST API](#8-fastapi-and-rest-api)
- [9. Ticket Lifecycle and SLA Engine](#9-ticket-lifecycle-and-sla-engine)
- [10. Authentication, Authorization and Security](#10-authentication-authorization-and-security)
- [11. LLM Integration and Human-in-the-Loop](#11-llm-integration-and-human-in-the-loop)
- [12. Testing and Quality Assurance](#12-testing-and-quality-assurance)
- [13. Technology Stack and Dependencies](#13-technology-stack-and-dependencies)
- [14. Architecture Decision Records (ADRs)](#14-architecture-decision-records-adrs)
- [15. Limitations and Future Improvements](#15-limitations-and-future-improvements)
- [16. Difficult Technical Interview Questions (36 Questions)](#16-difficult-technical-interview-questions-36-questions)
- [17. Project-Based Interview Scenarios (12 Scenarios)](#17-project-based-interview-scenarios-12-scenarios)
- [18. Honest Answers to Difficult Interviewer Questions](#18-honest-answers-to-difficult-interviewer-questions)
- [19. Practical Revision Sheet](#19-practical-revision-sheet)
- [20. Final Interview Practice](#20-final-interview-practice)

---

## 1. Project Overview and Introduction

- **What it is:** The **Customer Support Intelligence Platform (CSIP)** is a multi-channel support ticket triage, SLA tracking, and operations platform built with **FastAPI**, **PostgreSQL 16**, **SQLAlchemy (`2.1.9`, 2.0-style ORM)**, **Scikit-learn**, **single-call SLA-aware LLM drafting**, and a **REST-isolated Streamlit UI**.
- **Problem solved:** Eliminates manual ticket triage delay, subjective priority assignment, polling-based SLA blind spots, and slow agent thread comprehension.
- **Intended users:**
  - **Customers (`CUSTOMER`):** Submit tickets across `WEB`, `EMAIL`, `CHAT`, and `WHATSAPP`, and track sanitized status without staff login.
  - **Support Agents (`AGENT`):** Work prioritized queues, review AI summaries/drafts, reply, escalate, resolve, and close tickets.
  - **Supervisors (`SUPERVISOR`):** Assign tickets, override priority, and escalate with priority changes.
- **Difference from a traditional ticket system:** Instead of pure CRUD + manual tagging + cron/Celery SLA polling, CSIP runs in-memory ML classification with independent `0.65` confidence gates, computes dual Response/Resolution SLAs in $O(1)$ time on query, logs every mutation in an append-only `ticket_events` table, and drafts SLA-aware replies via a human-in-the-loop LLM helper. (Sentiment analysis is intentionally excluded.)

### Spoken Introduction Scripts

#### 30-Second Introduction

> "I built the Customer Support Intelligence Platform using FastAPI, PostgreSQL 16, Scikit-learn, and Streamlit. When a customer submits a ticket, the backend runs TF-IDF and two trained Logistic Regression models to predict Category and Priority, applies independent 0.65 confidence gates with safe fallbacks, routes the ticket, and calculates Response and Resolution SLA deadlines dynamically in $O(1)$ time without Celery or Redis. It also includes a human-in-the-loop single-call LLM assistant for summaries and reply drafts, plus role-based access control."

#### 2-Minute Explanation

> "In traditional support desks, agents spend a lot of time manually reading, categorizing, and prioritizing tickets, and SLA timers often rely on periodic background jobs that can lag. In this project, I separated the architecture into a Streamlit frontend and a FastAPI backend communicating strictly over REST APIs. When a ticket comes in via `POST /api/v1/tickets`, `PredictionService` cleans the subject and description using a shared preprocessing function and runs two Scikit-learn classifiers trained on 10,000 labeled tickets: a 6-class Category model and a 4-class Priority model. Rather than blindly trusting every prediction, `RoutingService` enforces independent `0.65` confidence gates—falling back to `TECHNICAL` for low-confidence categories and `MEDIUM` for low-confidence priorities while setting `requires_human_review=True`. It then calculates dual Response and Resolution SLA deadlines and evaluates compliance dynamically on query with freeze semantics on first response and resolution. All state transitions are persisted in PostgreSQL 16 with an application-managed append-only `ticket_events` audit trail, and an optional single-call OpenAI assistant with offline template fallback helps agents draft SLA-aligned replies without ever auto-sending."

#### 5-Minute Technical Walkthrough

> "Let me walk through the architecture layer by layer. At the presentation tier (`src/ui/`), I built a Streamlit app strictly isolated under ADR 0006—it communicates with FastAPI exclusively through `SupportAPIClient` using `httpx`, and we verify zero imports of `src.database`, `src.services`, or `src.ml` in a clean subprocess test. Unauthenticated visitors only see the Customer Portal (`Submit Ticket` and `Track Ticket Status`), while staff sign in with `X-API-Key` validated against the backend.
>
> In the FastAPI layer (`src/api/`), `create_app()` warms up the serialized `.joblib` models during `lifespan` startup and probes PostgreSQL via `SELECT 1`. Authentication uses constant-time `hmac.compare_digest()` behind an `ActorContext` and `require_roles()` dependency seam—currently supporting `AGENT` and `SUPERVISOR` API keys, and designed so JWT + `bcrypt` can replace it later without touching routers or services.
>
> For ML (`src/ml/train.py`), we use an 80/20 stratified split with `random_state=42`, fit `TfidfVectorizer` strictly on the 80% training split to avoid leakage, and compare four algorithms—`LogisticRegression`, `MultinomialNB`, `CalibratedLinearSVC`, and `RandomForest`—selecting the winner per task via 5-fold Stratified CV Macro-F1. In production serving (`src/services/prediction_service.py`), probabilities are validated and passed to `routing_service.py` for independent `0.65` confidence gates and $O(1)$ dual-SLA calculation.
>
> Finally, `TicketService` orchestrates atomic PostgreSQL transactions across `customers`, `tickets`, `ticket_messages`, and `ticket_events`, enforcing terminal `409 Conflict` guards on `RESOLVED` and `CLOSED` tickets, while `LLMService` provides single-call JSON-mode summaries with deterministic `template-fallback` and DB caching."

---

## 2. Business Problem and Requirements

- **Concept:** Translating support bottlenecks into measurable functional (`BR-001`–`BR-072`) and non-functional (`NFR-001`–`NFR-006`) requirements.
- **Project implementation:** Documented in `docs/BRD.md`: multi-channel intake (`WEB`, `EMAIL`, `CHAT`, `WHATSAPP`), 6-category routing, 4-level priority prediction, independent `0.65` confidence gates, dual Response/Resolution SLAs, `AGENT`/`SUPERVISOR` RBAC, HITL LLM drafting, and MTTR analytics (overall, by category, by department).
- **Why this approach:** Keeps business rules deterministic and auditable while letting ML accelerate triage safely.
- **Interview answer:** "The core business goal is reducing triage latency and preventing SLA breaches without sacrificing safety. Every automated ML or LLM output has a deterministic safeguard: `0.65` confidence gates for ML and human-in-the-loop review for LLM drafts."
- **Follow-up questions:**
  - *Why exclude sentiment analysis?* Keeping scope focused on Category and Priority avoids adding noisy subjective labels that don't drive routing or SLA deadlines.
  - *How would you measure business success?* Track reduction in manual re-routing rate, percentage of tickets meeting Response and Resolution SLAs, and MTTR trend by category/department (`GET /api/v1/analytics/summary`).
- **Evidence:** `docs/BRD.md`, `src/services/routing_service.py`, `src/services/ticket_service.py`.

---

## 3. Complete System Architecture

- **Concept:** Three-tier REST-decoupled web architecture separating UI, API/business services, and relational/ML persistence.
- **Project implementation:**
  - **Frontend (`src/ui/`):** Streamlit `:8501` $\rightarrow$ `SupportAPIClient` (`httpx`) $\rightarrow$ HTTP JSON.
  - **Backend (`src/api/`):** FastAPI `:8000` with 5 routers (`health`, `tickets`, `ml`, `llm`, `analytics`), `ActorContext` + `require_roles()`, `SlidingWindowRateLimiter`, Pydantic v2 schemas, and centralized exception handlers.
  - **Services (`src/services/`):** `TicketService`, `PredictionService`, `RoutingService`, `LLMService`.
  - **Persistence (`src/database/`, `alembic/`, `saved_models/`):** PostgreSQL 16 + SQLAlchemy (`2.1.9`, 2.0-style ORM) + Alembic + `.joblib` artifacts.

```mermaid
%%{init: {'flowchart': {'wrappingWidth': 450, 'subGraphTitleMargin': {'top': 8, 'bottom': 18}}}}%%
flowchart TD
    subgraph UI["Streamlit Frontend (:8501) — ADR 0006 REST-Only"]
        Portal[Public Customer Portal]
        Staff[Staff Console]
        Client[SupportAPIClient - httpx]
        Portal --> Client
        Staff --> Client
    end

    subgraph API["FastAPI Backend (:8000)"]
        Main[create_app & lifespan]
        Auth[X-API-Key Auth & RBAC]
        Routers[health, tickets, ml, llm, analytics]
        Main --> Routers --> Auth
    end

    subgraph Core["Services & ML"]
        TS[TicketService]
        PS[PredictionService]
        RS[RoutingService]
        LS[LLMService]
        TS --> PS & RS
        PS --> RS
    end

    subgraph Data["PostgreSQL 16 & Artifacts"]
        PG[(5 Relational Tables)]
        Models[(saved_models/*.joblib)]
        OpenAI[OpenAI API - Optional]
    end

    Client -->|HTTP JSON| Main
    Routers --> TS & PS & LS
    TS --> PG
    LS --> PG
    LS -.-> OpenAI
    PS --> Models
```

- **Why this approach:** FastAPI gives Pydantic v2 validation and OpenAPI docs; Streamlit gives rapid Python-native dashboards while remaining replaceable via REST (ADR 0006); PostgreSQL 16 enforces ACID transactions and relational constraints (ADR 0002).
- **Interview answer:** "Each layer has one job: `src/ui` only renders and calls REST endpoints, `src/api` handles HTTP validation/auth/error mapping, `src/services` holds domain and ML logic, and `src/database` manages repositories and ACID transactions."
- **Follow-up questions:**
  - *Why separate frontend and backend?* Decoupling via `/api/v1/*` lets us swap Streamlit for React later without changing backend logic, and prevents UI code from bypassing API validation or RBAC.
  - *Are FastAPI routes `async` or `sync`?* Route handlers are synchronous `def` functions running on FastAPI's threadpool because SQLAlchemy uses synchronous `psycopg2-binary`.
- **Evidence:** `src/api/main.py`, `src/ui/api_client.py`, `src/database/session.py`, `docs/adr/0001`–`0006`.

---

## 4. End-to-End Ticket Processing Workflow

- **Concept:** Complete lifecycle from customer submission through ML triage, routing, SLA initialization, staff handling, resolution, and closure.
- **Project implementation:** `create_ticket()` in `src/services/ticket_service.py` validates input via `TicketCreateRequest`, checks `SUPERVISOR` authorization if `priority_override` is set, calls `PredictionService.predict_and_route()`, upserts `Customer`, flushes `Ticket` to get `id` and generate `CS-{10000 + id}`, inserts the initial `CUSTOMER` `TicketMessage`, appends `TICKET_CREATED` (and `PRIORITY_OVERRIDE` if overridden) to `ticket_events`, and commits.

```mermaid
flowchart TD
    Sub[POST /api/v1/tickets] --> Val[Pydantic Validation]
    Val --> Auth{priority_override?}
    Auth -->|Non-null & Not Supervisor| E403[403 Forbidden]
    Auth -->|Allowed| ML[PredictionService: Category & Priority]
    ML --> Gate[RoutingService: 0.65 Gates & Dual SLA]
    Gate --> DB[(Insert Customer, Ticket, Message, Event)]
    DB --> Open[Status: OPEN]
    Open -->|Supervisor /assign| Ass[Status: ASSIGNED]
    Open & Ass -->|Staff /reply| Prog[Status: IN_PROGRESS - Freeze Response SLA]
    Open & Ass & Prog -->|Staff /escalate| Esc[Status: ESCALATED]
    Open & Ass & Prog & Esc -->|Staff /resolve| Res[Status: RESOLVED - Freeze Resolution SLA]
    Res -->|Staff /close| Clo[Status: CLOSED - 409 on mutations]
```

- **Automatic vs. Human Actions:**
  - **Automatic:** `CS-XXXXX` generation, TF-IDF + ML predictions, confidence-gate fallbacks, department routing, SLA deadline calculation, `TICKET_CREATED` audit event.
  - **Human-Required:** Supervisor `assign` / `priority_override` / escalation priority change, Agent/Supervisor reply drafting & sending (never auto-sent), escalation, resolution, and closure.
- **Interview answer:** "Ticket intake is atomic: ML classification, confidence gates, SLA deadlines, customer upsert, message creation, and the `TICKET_CREATED` event all commit in one SQLAlchemy transaction, so we never end up with a ticket without an audit record or SLA deadline."
- **Follow-up questions:**
  - *Why flush before assigning `ticket_number`?* PostgreSQL assigns the autoincrement `id` on `flush()`, allowing deterministic `CS-{10000 + ticket.id}` generation without race conditions or separate sequences.
- **Evidence:** `src/api/routes/tickets.py`, `src/services/ticket_service.py` (`create_ticket`, `assign_ticket`, `post_agent_reply`, `escalate_ticket`, `resolve_ticket`, `close_ticket`).

---

## 5. Machine Learning Pipeline

- **Concept:** Supervised multiclass text classification pipeline turning raw ticket text into Category and Priority predictions.
- **Project implementation (`src/ml/preprocessing.py`, `src/ml/train.py`, `saved_models/model_metadata.json`):**
  - **Dataset:** `data/processed/support_tickets_10k.csv` — **10,000 rows, 4 columns** (`subject`, `description`, `category`, `priority`), `0` dropped rows.
    - Category counts: `DELIVERY` (2,100), `PAYMENT` (2,000), `ACCOUNT` (1,600), `REFUND` (1,600), `TECHNICAL` (1,500), `CANCELLATION` (1,200).
    - Priority counts: `MEDIUM` (3,611), `HIGH` (3,135), `LOW` (1,868), `CRITICAL` (1,386).
  - **Preprocessing (`clean_ticket_text()`):** Combines `subject` + `description`, normalizes order/transaction IDs and currency amounts into semantic tokens (`order_id_token`, `txn_id_token`, `currency_amount`), expands shorthand (`pls`/`plz` $\rightarrow$ `please`, `txn` $\rightarrow$ `transaction`, `acct` $\rightarrow$ `account`, `asap` $\rightarrow$ `as soon as possible`), lowercases, replaces punctuation with spaces, and collapses whitespace. Shared identically between training and serving.
  - **Split & Stratification:** `split_dataset()` performs an **80/20 stratified split** (`8,000` train / `2,000` test, `random_state=42`) on `category__priority` so joint class proportions stay balanced.
  - **TF-IDF Vectorization:** `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)` fit **only on `train_df["cleaned_text"]`**, then `.transform()` on `test_df["cleaned_text"]`.
  - **4 Candidate Models (`build_candidate_models()`):**
    1. **Logistic Regression** (`max_iter=1000`, `random_state=42`): Linear log-odds classifier; outputs well-calibrated probabilities, fast on sparse TF-IDF, strong baseline for high-dimensional text; assumes linear separability.
    2. **Multinomial Naive Bayes** (`alpha=0.5`): Generative probabilistic model using word/n-gram counts under conditional independence; very fast, works well on small/medium text, but independence assumption can distort probability calibration.
    3. **Calibrated LinearSVC** (`CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=2000, dual="auto"), method="sigmoid", cv=3)`): Maximum-margin linear hyperplane wrapped in Platt sigmoid calibration so `.predict_proba()` is available for the `0.65` confidence gate; great for sparse TF-IDF, slower to fit due to 3-fold calibration.
    4. **Random Forest** (`n_estimators=200`, `max_depth=40`, `n_jobs=-1`, `random_state=42`): Bagged decision tree ensemble; captures non-linear interactions, but high-dimensional sparse TF-IDF (5,000 features) is less natural for axis-aligned tree splits and slower to train/serve.
  - **Model Selection & Evaluation (`evaluate_models_for_task()`):** Runs **5-fold Stratified CV (`scoring="f1_macro"`)** strictly inside `X_train_vec`. Selects `best_name = max(cv_scores, key=lambda k: cv_scores[k])` (exact ties fall back to insertion order in `build_candidate_models()`, i.e., `LogisticRegression` first; **test metrics never participate in model selection**). Then fits all 4 on the full 80% training split and evaluates once on the untouched 20% test split (Accuracy, Macro/Weighted Precision/Recall/F1, Log Loss, Confusion Matrix).
  - **Held-Out Test Results (`saved_models/model_metadata.json`, `training_date`: `2026-11-30T14:24:00.406704+00:00`):**
    - **Category (selected: `LogisticRegression`):** All 4 models scored `1.0` test `accuracy` / `f1_macro` (`LogisticRegression` `log_loss=0.058328`, `CalibratedLinearSVC` `log_loss=0.002308`).
    - **Priority (selected: `LogisticRegression`):** `LogisticRegression` (`cv_f1_macro=0.956168`, `accuracy=0.96`, `f1_macro=0.960343`, `log_loss=0.219422`), `CalibratedLinearSVC` (`cv_f1_macro=0.956168`, `accuracy=0.96`, `f1_macro=0.960343`, `log_loss=0.204128`), `MultinomialNB` (`cv_f1_macro=0.956002`, `accuracy=0.96`, `f1_macro=0.960343`), `RandomForest` (`cv_f1_macro=0.952073`, `accuracy=0.958`, `f1_macro=0.958272`).
  - **Persistence & Serving:** Saved via `joblib` (`tfidf_vectorizer.joblib`, `category_model.joblib`, `priority_model.joblib`, `model_metadata.json`) and loaded once into memory in `PredictionService.load_models()` during FastAPI `lifespan`.

- **Why this approach:** TF-IDF + linear models give sub-50 ms CPU inference without GPU overhead; Macro-F1 protects minority classes like `CRITICAL` (13.86%); fitting TF-IDF and running CV strictly on the 80% train split prevents data leakage.
- **Interview answer:** "We prevent leakage in three ways: first, we split 80/20 stratified before fitting `TfidfVectorizer`; second, we run 5-fold Stratified CV strictly inside the training split; third, `max(cv_scores)` picks the winner without looking at test-set accuracy or log loss. We chose Macro-F1 because `CRITICAL` is only ~14% of tickets, so unweighted accuracy alone would hide errors on urgent tickets."
- **Follow-up questions:**
  - *Why TF-IDF instead of embeddings/BERT?* Fast CPU inference, low memory footprint, deterministic behavior, and interpretable n-gram features without GPU hosting.
  - *Why did Category score 1.0 on the test set?* `support_tickets_10k.csv` has clean, separable category phrasing; I explicitly treat that as a dataset characteristic rather than claiming 100% accuracy on unseen real-world tickets.
  - *What happens when a new category appears?* Without retraining, the classifier maps to the closest existing class (often with lower probability, triggering the `0.65` gate $\rightarrow$ `TECHNICAL` + `requires_human_review=True`); supporting a new label requires updating `CATEGORY_DEPARTMENT_MAP`, adding labeled data, and running `python -m src.ml.train`.
- **Evidence:** `src/ml/preprocessing.py`, `src/ml/train.py`, `src/services/prediction_service.py`, `saved_models/model_metadata.json`.

---

## 6. Confidence Gates and Fallback Mechanism

- **Concept:** Separating raw ML prediction (`predicted_*`) from operational decision-making (`department`, `priority`, `requires_human_review`) using probability thresholds.
- **Project implementation (`src/services/routing_service.py`):**
  - **Model prediction vs. confidence:** `predict_proba()` returns class probabilities; the max probability is `category_confidence` or `priority_confidence`.
  - **Independent `0.65` gates:**
    - `assign_department()` checks **only** `category_confidence >= 0.65`; if lower or `None`, falls back to `Department.TECHNICAL`.
    - `assign_priority()` checks Supervisor `priority_override` first (bypassing the priority gate if provided); otherwise checks **only** `priority_confidence >= 0.65`, falling back to `TicketPriority.MEDIUM`.
    - `should_require_human_review()` returns `True` if **either** `category_confidence` or `priority_confidence` is `None` or `< 0.65` (even when `priority_override` is supplied).
- **Why this approach:** Independent gates ensure a borderline Category score (e.g., `0.64`) does not suppress a high-confidence `CRITICAL` Priority prediction (e.g., `0.81`).
- **Interview answer:** "A high-accuracy model can still encounter ambiguous or out-of-distribution text. By enforcing independent `0.65` gates in `routing_service.py`, low category confidence safely routes to `TECHNICAL` and low priority confidence defaults to `MEDIUM`, while flagging `requires_human_review=True` for staff."
- **Follow-up questions:**
  - *How is `0.65` configured?* Via `CONFIDENCE_THRESHOLD` in `src/core/config.py` (default `0.65`, validated in `[0.0, 1.0]`).
- **Evidence:** `src/services/routing_service.py` (`should_require_human_review`, `assign_department`, `assign_priority`, `route_ticket`).

---

## 7. Database Design and PostgreSQL

- **Concept:** Relational schema with ACID guarantees, check constraints, indexes, and versioned migrations.
- **Project implementation (`src/database/models.py`, `src/database/session.py`, `alembic/versions/0001_initial_initial_schema.py`):**
  - **5 Tables (all integer autoincrement PKs; no UUID PKs, no `users` table, no `closed_at` column):**
    1. `customers`: `id`, `name`, `email` (unique, indexed), `phone`, `created_at`.
    2. `tickets`: `id`, `ticket_number` (`CS-XXXXX`, unique, indexed), `customer_id` (FK `RESTRICT`), `subject`, `description`, `channel`, `predicted_category`, `predicted_priority`, `priority`, `priority_override`, `department`, `category_confidence`, `priority_confidence`, `requires_human_review`, `status`, `assigned_to`, `sla_status`, `response_sla_status`, `resolution_sla_status`, `sla_response_deadline`, `sla_resolution_deadline`, `first_responded_at`, `resolved_at`, `llm_summary`, `suggested_response`, `created_at`, `updated_at`.
    3. `ticket_messages`: `id`, `ticket_id` (FK `RESTRICT`), `sender_type` (`CUSTOMER`/`AGENT`), `message_body`, `created_at`.
    4. `ticket_events`: `id`, `ticket_id` (FK `RESTRICT`), `event_type`, `old_value`, `new_value`, `triggered_by`, `notes`, `created_at` + composite index `ix_ticket_events_ticket_id_created_at`.
    5. `model_evaluations`: `id`, `task_name` (`category`/`priority`), `model_name`, `accuracy`, `precision_macro`, `recall_macro`, `f1_macro`, `confusion_matrix` (`JSONB` on PostgreSQL, `JSON` on SQLite), `is_best_model`, `trained_at` + unique `(task_name, model_name)`.
  - **Pooling & Transactions:** `create_db_engine()` sets `pool_pre_ping=True`, `pool_size=5`, `max_overflow=10`. `get_db()` yields a `Session`, commits on clean exit, rolls back on exception, and closes.
  - **Audit Trail Note:** `TicketEventRepository` only exposes `add_event()` and `list_by_ticket()`, and `ondelete="RESTRICT"` blocks cascade deletion, making `ticket_events` an **application-managed append-only audit trail**—not DB-trigger-enforced immutability against privileged direct SQL.
- **Why this approach:** PostgreSQL enforces foreign keys, check constraints, and `JSONB` for confusion matrices; integer PKs keep `CS-{10000 + id}` simple until a future `users` table (ADR 0005) is added.
- **Interview answer:** "We use five normalized tables with `ondelete='RESTRICT'` so no customer, message, or audit event can be silently cascade-deleted. `tickets` stores materialized current state for fast indexed queue queries, while `ticket_events` records an application-managed append-only audit trail."
- **Follow-up questions:**
  - *How is ticket closure timestamped if there's no `closed_at` column?* Via `tickets.updated_at` and the `CLOSED` row's `created_at` in `ticket_events`; `TicketDetailResponse.closed_at` returns `null`.
- **Evidence:** `src/database/models.py`, `src/database/session.py`, `src/database/repository.py`, `alembic/versions/0001_initial_initial_schema.py`.

---

## 8. FastAPI and REST API

- **Concept:** Versioned JSON REST API with strict schema validation, dependency injection, and typed HTTP error mapping.
- **Project implementation:** `/health` + 14 routes under `/api/v1` (`src/api/routes/`):
  - `GET /health` (Public): Returns `status` (`ok`/`degraded`), `database_connected`, `models_loaded`.
  - `POST /api/v1/tickets` (Public; `priority_override` requires `SUPERVISOR`): `TicketCreateRequest` $\rightarrow$ `TicketDetailResponse` (`201`).
  - `POST /api/v1/tickets/status` (Public, rate-limited `429`): `CustomerTicketStatusRequest` $\rightarrow$ `CustomerTicketStatusResponse` (`404` uniform on miss/mismatch).
  - `GET /api/v1/tickets` (Staff): `TicketFilterParams` $\rightarrow$ `TicketListResponse`.
  - `GET /api/v1/tickets/{ticket_identifier}` (Staff): `TicketDetailResponse`.
  - `POST /api/v1/tickets/{ticket_identifier}/assign` (`SUPERVISOR`): `TicketAssignRequest` $\rightarrow$ `TicketDetailResponse`.
  - `POST /api/v1/tickets/{ticket_identifier}/reply` (Staff): `TicketReplyRequest` $\rightarrow$ `TicketDetailResponse`.
  - `PATCH /api/v1/tickets/{ticket_identifier}/priority` (`SUPERVISOR`): `TicketPriorityOverrideRequest` $\rightarrow$ `TicketDetailResponse`.
  - `POST /api/v1/tickets/{ticket_identifier}/escalate` (Staff; `new_priority` requires `SUPERVISOR`): `TicketEscalateRequest` $\rightarrow$ `TicketDetailResponse`.
  - `POST /api/v1/tickets/{ticket_identifier}/resolve` (Staff): `TicketResolveRequest` $\rightarrow$ `TicketDetailResponse`.
  - `POST /api/v1/tickets/{ticket_identifier}/close` (Staff): `TicketCloseRequest` $\rightarrow$ `TicketDetailResponse`.
  - `POST /api/v1/tickets/{ticket_identifier}/summarize` (Staff): `LLMSummarizeRequest` $\rightarrow$ `LLMSummarizeResponse`.
  - `POST /api/v1/ml/predict` (Staff): `MLPredictRequest` $\rightarrow$ `MLPredictResponse`.
  - `GET /api/v1/ml/benchmarks` (Staff): `ModelBenchmarkResponse`.
  - `GET /api/v1/analytics/summary` (Staff): `TicketAnalyticsResponse`.
- **Error Mapping (`src/api/exceptions.py`):** `401` (`AuthenticationError`), `403` (`AuthorizationError`), `404` (`TicketNotFoundError`), `409` (`InvalidStateTransitionError`), `422` (`InvalidPredictionInputError` / Pydantic validation), `429` (`RateLimitExceededError` + `Retry-After`).
- **Evidence:** `src/api/main.py`, `src/api/routes/*.py`, `src/schemas/*.py`, `src/api/exceptions.py`.

---

## 9. Ticket Lifecycle and SLA Engine

- **Concept:** Finite state machine (`OPEN`, `ASSIGNED`, `IN_PROGRESS`, `ESCALATED`, `RESOLVED`, `CLOSED`) paired with deterministic $O(1)$ dual-SLA evaluation.
- **Project implementation (`src/services/routing_service.py`, `src/services/ticket_service.py`):**

| Priority | Response SLA | Resolution SLA |
| :--- | :---: | :---: |
| `CRITICAL` | 1 hour | 4 hours |
| `HIGH` | 4 hours | 12 hours |
| `MEDIUM` | 12 hours | 24 hours |
| `LOW` | 24 hours | 48 hours |

- **Thresholds & Freeze:** `APPROACHING_SLA_RATIO=0.75` (`ON_TRACK` `< 0.75`, `APPROACHING_DEADLINE` `0.75` to `< 1.0`, `BREACHED` `ref_time >= deadline`). Response SLA freezes permanently at `first_responded_at`; Resolution SLA freezes permanently at `resolved_at`.
- **Priority Override Safety (`_compute_override_deadlines()`):** Recalculates deadlines from `created_at` while refusing to change an already-frozen Response SLA outcome or erase an existing breach.
- **Terminal Transitions (`409`):** `RESOLVED` rejects reply/assign/escalate/re-resolve; `close_ticket()` requires `RESOLVED`; `CLOSED` rejects all further lifecycle mutations with `409 Conflict`.
- **Interview answer:** "Because SLA status is a pure function of `created_at`, `deadline`, and either `first_responded_at`/`resolved_at` or `now`, we compute it in $O(1)$ on read without Celery or Redis. Freezing at event timestamps guarantees historical breaches aren't erased when a ticket is resolved or overridden."
- **Evidence:** `src/services/routing_service.py`, `src/services/ticket_service.py`.

---

## 10. Authentication, Authorization and Security

- **Concept:** Server-enforced authentication, RBAC, anti-enumeration, and secret hygiene.
- **Project implementation (`src/api/auth.py`, `src/api/dependencies.py`, `src/ui/state.py`):**
  - **Staff Auth:** `X-API-Key` header matched in constant time via `hmac.compare_digest()` against `AGENT_API_KEY` and `SUPERVISOR_API_KEY`. Missing/invalid/unconfigured keys fail closed (`401`).
  - **RBAC:** `ActorContext` + `require_roles()` restrict `priority_override` on creation, `/assign`, `/priority`, and `new_priority` on `/escalate` to `SUPERVISOR` (`403` for `AGENT`).
  - **UI Auth Note:** Because the backend has no dedicated role-identification endpoint, `src/ui/state.py` tracks the user's selected `ui_role` after validating the key against `GET /api/v1/analytics/summary`, while backend RBAC remains authoritative on every request.
  - **Public Lookup Protection:** `POST /api/v1/tickets/status` uses constant-time email comparison, uniform `404`, sanitized output, and an in-memory `SlidingWindowRateLimiter` (`10` req / `60s` per IP, `429` + `Retry-After`).
- **Evidence:** `src/api/auth.py`, `src/api/dependencies.py`, `src/ui/state.py`.

---

## 11. LLM Integration and Human-in-the-Loop

- **Concept:** Single-call LLM helper providing summaries and SLA-aligned reply drafts with deterministic fallback and human approval.
- **Project implementation (`src/services/llm_service.py`, `src/api/routes/llm.py`, `src/ui/components/agent_workbench.py`):**
  - Sends one JSON-mode OpenAI request (`OPENAI_MODEL`, default `gpt-4o-mini`) via `httpx` with customer name, category, priority, message, and SLA hours/deadline. (No multi-agent loops, and not a replacement for ML classification.)
  - Validates that generated replies do not promise conflicting SLA hours; falls back to `template-fallback` if `OPENAI_API_KEY` is blank or an API call fails; reuses persisted drafts (`source="cached"`, `model_used="cached-draft"`) unless `force_regenerate=true`.
  - **HITL:** Replies are never auto-sent; the Agent Workbench requires explicit review/confirmation and protects manually edited drafts from silent overwrite.
- **Evidence:** `src/services/llm_service.py`, `src/schemas/llm.py`, `src/ui/components/agent_workbench.py`.

---

## 12. Testing and Quality Assurance

- **Concept:** Automated verification across unit, contract, UI isolation, and PostgreSQL integration layers.
- **Project implementation:** Python standard-library **`unittest`** across **22 modules** in `tests/test_*.py`:
  - Unit & service: `test_config.py`, `test_schemas.py`, `test_routing_service.py`, `test_prediction_service.py`, `test_llm_service.py`, `test_ticket_service.py`.
  - Database: `test_database_models.py`, `test_database_session.py`, `test_database_migrations_and_seed.py`, `test_database_repository.py`.
  - API & PG16 E2E: `test_api_auth.py`, `test_api_routes.py`, `test_api_e2e_postgres.py` (live PG16 tests skip cleanly when PG16 is unreachable and clean up tracked UUID-tagged test rows).
  - UI: `tests/test_ui_*.py` using Streamlit `AppTest`, `httpx.MockTransport`, and clean-subprocess ADR 0006 import-isolation checks.
- **Command:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`
- **Evidence:** `tests/test_*.py`.

---

## 13. Technology Stack and Dependencies

| Technology | Verified Version | Purpose in This Project |
| :--- | :--- | :--- |
| Python | `3.11.9` | Core runtime (`.venv`) |
| `fastapi` / `uvicorn[standard]` | `0.165.0` / `0.55.0` | REST API framework & ASGI server |
| `pydantic` / `pydantic-settings` | `2.14.4` (transitive) / `2.16.3` | Schema validation & `.env` configuration |
| PostgreSQL | `16` | Primary relational database (`customer_support_pg16`) |
| `sqlalchemy` / `psycopg2-binary` / `alembic` | `2.1.9` / `2.9.13` / `1.20.1` | 2.0-style ORM, PG driver & schema migrations |
| `scikit-learn` / `pandas` / `numpy` / `scipy` / `joblib` | `1.9.1` / `3.1.1` / `2.4.6` / `1.17.1` / `1.6.0` | ML preprocessing, training, evaluation & `.joblib` serving |
| `httpx` | `0.29.0` | OpenAI HTTP calls & UI `SupportAPIClient` |
| `streamlit` / `plotly` | `1.68.0` / `7.2.0` | Customer Portal, Agent Workbench, Benchmarks & Analytics |
| Python `unittest` | Stdlib (`3.11.9`) | Automated test suite |

---

## 14. Architecture Decision Records (ADRs)

| ADR | Decision | Problem Addressed | Why Chosen & Trade-Off |
| :--- | :--- | :--- | :--- |
| **0001** | FastAPI | Need typed REST API + OpenAPI docs | Pydantic v2 validation + `/docs`; no built-in admin like Django |
| **0002** | PostgreSQL 16 + SQLAlchemy + Alembic | ACID ticket & audit integrity | Relational FKs, check constraints, `JSONB`; sync `psycopg2` vs async |
| **0003** | Query-driven $O(1)$ Dual SLA | Avoid fragile Celery/Redis polling | Zero broker overhead & real-time precision; outbound webhooks deferred |
| **0004** | 4-model ML benchmark + single-call LLM | Avoid arbitrary model choice & agent bloat | CV Macro-F1 selection + predictable JSON-mode LLM with fallback |
| **0005** | `ActorContext` + `require_roles()` seam | Secure RBAC now, JWT later | Interim `X-API-Key` active; JWT + `bcrypt` + `users` table deferred |
| **0006** | Decoupled Streamlit MVP via REST | Fast Python UI without backend coupling | Rapid delivery + clean path to React SPA; Streamlit rerun state |
| **0007** | State table + append-only `ticket_events` | Fast queue queries + audit history | Avoids full event-sourcing replay; DB triggers not yet added |

---

## 15. Limitations and Future Improvements

- **Implemented:** FastAPI REST API, 5-table PG16 schema, Alembic `0001_initial`, 4-model ML training/serving, independent `0.65` gates, $O(1)$ dual SLA, HITL LLM + fallback/cache, `X-API-Key` RBAC, rate-limited `/tickets/status`, decoupled Streamlit UI.
- **Partially Implemented / Interim:** Shared `X-API-Key` credentials (no per-user identities), per-process in-memory rate limiter, application-managed append-only `ticket_events` (no DB triggers against privileged SQL), `closed_at` tracked via `updated_at`/`CLOSED` event rather than dedicated column, workbench live-SLA sort over 200-ticket fetched window.
- **Not Implemented / Future:** JWT + `bcrypt` + `users` table (ADR 0005), Redis distributed rate limiting, Celery/Redis outbound breach webhooks (ADR 0003), `Dockerfile`/`docker-compose.yml`/CI/CD/TLS/automated backups, model drift monitoring & automated retraining, React/Next.js SPA (ADR 0006).

---

## 16. Difficult Technical Interview Questions (36 Questions)

1. **Why did you choose `hmac.compare_digest()` over `==` for API keys and email matching?**
   `==` short-circuits on the first mismatched byte, leaking timing side-channel information; `hmac.compare_digest()` runs in constant time (`src/api/auth.py`, `src/services/ticket_service.py`).
2. **How does `Settings` in `src/core/config.py` prevent silent misconfiguration?**
   Pydantic v2 `field_validator`s enforce finite `[0.0, 1.0]` `CONFIDENCE_THRESHOLD`, `(0.0, 1.0)` `APPROACHING_SLA_RATIO`, valid `DATABASE_URL` prefixes, `http/https` `API_BASE_URL` without query/fragments, and normalize blank API keys to `None`.
3. **Why use `extra="forbid"` on Pydantic request schemas like `TicketCreateRequest`?**
   Rejects unexpected or typoed client fields with `422` instead of silently ignoring them (e.g., catching `priority` instead of `priority_override`).
4. **How does FastAPI `Depends()` enable clean testing and future JWT migration?**
   Routes depend on `require_roles()` and `get_ticket_service_dep()`; tests override dependencies cleanly, and swapping `resolve_actor_from_api_key()` for JWT decoding leaves routers untouched.
5. **Why does `get_db()` in `src/database/session.py` set `expire_on_commit=False`?**
   Prevents detached-instance attribute expiration after `commit()` when FastAPI serializes ORM objects.
6. **Why use `ondelete="RESTRICT"` and `passive_deletes=True` on all foreign keys?**
   Blocks accidental cascade deletion of customers, messages, or audit events at both ORM and PostgreSQL levels (`src/database/models.py`).
7. **What is the difference between `flush()` and `commit()` in `create_ticket()`?**
   `flush()` sends the `INSERT` to PostgreSQL to obtain the autoincrement `ticket.id` so `CS-{10000 + id}` can be set inside the same transaction before `commit()`.
8. **Why is `ModelEvaluation.confusion_matrix` typed as `JSON().with_variant(JSONB(), "postgresql")`?**
   Uses binary-indexed `JSONB` on PostgreSQL 16 while staying compatible with standard `JSON` in SQLite unit tests.
9. **How do you prevent train-serving skew in NLP preprocessing?**
   Both `src/ml/train.py` and `src/services/prediction_service.py` call the exact same `clean_ticket_text()` function in `src/ml/preprocessing.py`.
10. **Why replace order IDs (`ord-123`) and currency amounts (`₹2,500`) with tokens like `order_id_token`?**
    High-cardinality numbers add vocabulary noise and risk overfitting; semantic tokens preserve the signal ("mentions an order/amount") across unseen IDs.
11. **Why replace punctuation with spaces (`_PUNCT_RE.sub(" ", ...)`) instead of empty string?**
    Removing punctuation with `""` can merge adjacent words (e.g., `refund/payment` $\rightarrow$ `refundpayment`), creating out-of-vocabulary tokens.
12. **How does `train.py` prevent data leakage during TF-IDF vectorization?**
    `split_dataset()` splits 80/20 first, then `TfidfVectorizer.fit_transform()` runs strictly on `train_df`; `test_df` only sees `.transform()`.
13. **Why stratify on `category__priority` instead of just `category`?**
    Preserves joint `(category, priority)` class proportions across train and test splits, avoiding rare combinations disappearing from the test split.
14. **Why use `sublinear_tf=True` in `TfidfVectorizer`?**
    Applies $1 + \log(\text{tf})$, dampening repeated words in long complaint descriptions so length doesn't dominate term weights.
15. **Why wrap `LinearSVC` in `CalibratedClassifierCV`?**
    `LinearSVC` outputs uncalibrated decision-function margins rather than probabilities; Platt sigmoid calibration (`method="sigmoid"`) provides valid `.predict_proba()` values for the `0.65` confidence gate.
16. **Why select models using Macro-F1 instead of Accuracy?**
    Priority classes are imbalanced (`CRITICAL` 13.86% vs `MEDIUM` 36.11%); Macro-F1 weights every class equally so minority urgent classes matter as much as majority classes.
17. **Does `train.py` ever use held-out test metrics to break CV ties?**
    No. `max(cv_scores, key=lambda k: cv_scores[k])` selects strictly on 5-fold train CV Macro-F1, breaking exact ties by insertion order (`LogisticRegression` first).
18. **Why are `LogisticRegression` and `LinearSVC` well-suited to 5,000-feature sparse TF-IDF matrices?**
    Linear hyperplanes handle high-dimensional sparse text efficiently with low variance and fast inference, whereas `RandomForest` axis-aligned splits struggle on sparse bag-of-n-grams.
19. **How does `PredictionService` ensure thread-safe model loading?**
    Uses double-checked locking with `self._load_lock` (`threading.Lock()`) and `self._is_loaded` (`src/services/prediction_service.py`).
20. **Why validate that `predict_proba()` sums to `1.0` (`±1e-4`) and has no `NaN`/`Inf`?**
    Catches corrupted artifacts or numerical instability before invalid probabilities reach routing or database check constraints.
21. **Why use two independent `0.65` confidence gates instead of one combined score?**
    A ticket can have borderline Category confidence (`0.64`) yet unmistakable `CRITICAL` urgency (`0.81`); independent gates preserve `CRITICAL` SLA urgency while falling back only the uncertain dimension.
22. **Why does `should_require_human_review()` return `True` even when a Supervisor overrides priority?**
    Raw ML uncertainty on either dimension still signals an ambiguous ticket worth human awareness (`src/services/routing_service.py`).
23. **Why compute SLAs on query in $O(1)$ instead of running a Celery Beat cron job?**
    Polling every 60s is up to 59s stale and adds Redis/worker failure modes; `elapsed / total` from timestamps is exact, zero-broker, and sub-millisecond.
24. **How do you prevent historical SLA breaches from disappearing when a ticket is resolved or overridden?**
    `_evaluate_single_sla()` freezes `ref_time` at `first_responded_at` or `resolved_at`, and `_compute_override_deadlines()` rejects overrides that would alter an already-frozen Response SLA outcome.
25. **Why store both `predicted_priority`, `priority`, and `priority_override` in `tickets`?**
    Preserves raw ML output for auditing/monitoring alongside effective operational priority and explicit Supervisor override.
26. **Why does `TicketService` normalize all datetimes via `_ensure_utc()`?**
    Prevents `TypeError` on naive vs. aware datetime subtraction (especially across SQLite tests vs. PostgreSQL `TIMESTAMPTZ`).
27. **What prevents a `CLOSED` ticket from being modified?**
    Service methods check `_ACTIVE_STATES` or `RESOLVED` and raise `InvalidStateTransitionError`, mapped to HTTP `409 Conflict` in `src/api/exceptions.py`.
28. **Is `ticket_events` technically immutable at the PostgreSQL level?**
    No—it is an application-managed append-only log (`TicketEventRepository` has no update/delete methods, FKs use `RESTRICT`), but no DB triggers block privileged direct SQL.
29. **How does `POST /api/v1/tickets/status` prevent ticket-number enumeration?**
    Requires both `ticket_number` and `customer_email`, compares emails in constant time, returns the exact same `404` for missing ticket or email mismatch, and rate-limits by IP (`429`).
30. **What are the limitations of `SlidingWindowRateLimiter`?**
    In-memory per-process `deque` resets on server restart and isn't shared across multiple Uvicorn workers (`src/api/dependencies.py`).
31. **How does `LLMService` prevent hallucinated SLA promises?**
    Passes exact `sla_target_hours` and `sla_deadline` in the prompt and checks generated replies with regex (`_FUTURE_HOURS_PROMISE_RE`) against the SLA target.
32. **Why does `LLMService` return `source="cached", model_used="cached-draft"` on cache hits?**
    `tickets` persists `llm_summary` and `suggested_response` without separate model/source columns, so cached retrieval reports `"cached"` honestly while recomputing live `urgency_banner` and `suggested_action`.
33. **How is ADR 0006 UI isolation enforced and tested?**
    `tests/test_ui_api_client.py` imports `src.ui.*` in a clean subprocess and asserts `src.database`, `src.services`, and `src.ml` are absent from `sys.modules`.
34. **Why does `src/ui/app.py` pass `analytics_summary` from the KPI header into `render_operational_analytics_view()`?**
    Reuses the already-fetched `/api/v1/analytics/summary` response on normal Streamlit reruns to avoid duplicate backend requests.
35. **How does `tests/test_api_e2e_postgres.py` avoid corrupting live PostgreSQL data?**
    Uses UUID-tagged emails, records baseline counts (delta assertions instead of hardcoded zero), tracks created IDs, and performs FK-safe cleanup without touching `model_evaluations`.
36. **Why does `Agent Workbench` live-SLA sorting note a 200-ticket window?**
    Dynamic live SLA ratios are computed in Python over the fetched page/window (`limit <= 200`) rather than SQL-sorted across the whole table.

---

## 17. Project-Based Interview Scenarios (12 Scenarios)

1. **Low ML confidence on a ticket:**
   - *Code:* `routing_service.assign_department()` / `assign_priority()` / `should_require_human_review()`.
   - *Behavior:* Category `< 0.65` $\rightarrow$ `TECHNICAL`; Priority `< 0.65` $\rightarrow$ `MEDIUM`; `requires_human_review=True`.
   - *Improvement:* Active-learning review queue feeding misclassified tickets back into retraining.
2. **A new ticket category appears:**
   - *Code:* `src/ml/train.py`, `CATEGORY_DEPARTMENT_MAP` in `src/services/routing_service.py`.
   - *Behavior:* Current model predicts among the 6 known classes (likely low confidence $\rightarrow$ `TECHNICAL`).
   - *Improvement:* Update `CATEGORY_DEPARTMENT_MAP`, collect labeled examples, retrain via `src.ml.train`, and re-seed.
3. **Priority prediction is wrong (e.g., `LOW` instead of `CRITICAL`):**
   - *Code:* `POST /api/v1/tickets/{id}/escalate` (`new_priority`) or `PATCH /api/v1/tickets/{id}/priority`.
   - *Behavior:* Supervisor overrides priority; SLA deadlines recalculate from `created_at` and `PRIORITY_OVERRIDE` is logged.
4. **Supervisor overrides priority after first agent reply:**
   - *Code:* `TicketService._compute_override_deadlines()`.
   - *Behavior:* Recalculates resolution deadline; keeps response deadline locked (or rejects with `409` if narrowing would alter the already-frozen Response SLA status).
5. **PostgreSQL becomes unavailable:**
   - *Code:* `src/database/session.py` (`check_db_connection()`), `src/api/routes/health.py`.
   - *Behavior:* `/health` returns `status="degraded", database_connected=False`; DB-backed endpoints fail with `500`.
   - *Improvement:* Connection retry/circuit-breaker and external health-check alerting.
6. **ML artifacts are missing at startup:**
   - *Code:* `src/api/main.py` (`lifespan`), `src/services/prediction_service.py` (`load_models()`).
   - *Behavior:* `lifespan` logs a warning; `/health` reports `status="degraded", models_loaded=False`; `/tickets` or `/ml/predict` raises `FileNotFoundError`.
7. **OpenAI API times out or key is blank:**
   - *Code:* `src/services/llm_service.py` (`summarize_ticket()`).
   - *Behavior:* Automatically returns deterministic `template-fallback` (`source="fallback"`, `model_used="template-fallback"`) without failing the request.
8. **Ticket exceeds its Response or Resolution SLA:**
   - *Code:* `routing_service.evaluate_sla_status()`.
   - *Behavior:* `elapsed_ratio >= 1.0` and `ref_time >= deadline` $\rightarrow$ `BREACHED`, negative `remaining_minutes`, surfaced in queue and analytics.
   - *Improvement:* Add ADR 0003 async webhook alerts.
9. **An `AGENT` tries to assign a ticket or override priority:**
   - *Code:* `src/api/auth.py` (`require_roles(ROLE_SUPERVISOR)`), `src/api/routes/tickets.py`.
   - *Behavior:* FastAPI raises `AuthorizationError` $\rightarrow$ HTTP `403 Forbidden`.
10. **Someone sends a mutation to a `CLOSED` ticket:**
    - *Code:* `TicketService` (`_ACTIVE_STATES` / `RESOLVED` checks) + `src/api/exceptions.py`.
    - *Behavior:* Raises `InvalidStateTransitionError` $\rightarrow$ HTTP `409 Conflict`.
11. **ML model underperforms on unseen production phrasing:**
    - *Code:* `src/ml/preprocessing.py`, `src/ml/train.py`, `saved_models/`.
    - *Behavior:* Confidence gates catch uncertain text (`< 0.65`) and flag `requires_human_review=True`.
    - *Improvement:* Track Supervisor override rates and retrain on curated production data.
12. **Customer reports wrong classification on `CS-10044`-style ticket:**
    - *Code:* `PredictionService` + `routing_service.py`.
    - *Behavior:* Check stored `predicted_category`, `category_confidence`, `predicted_priority`, `priority_confidence`, and `requires_human_review`; if `< 0.65`, fallback (`TECHNICAL`/`MEDIUM`) worked as designed.

---

## 18. Honest Answers to Difficult Interviewer Questions

- **Is this production-ready?**
  > "It is production-style in architecture—ACID transactions, constant-time auth checks, input validation, and clean tests—but not yet production-hardened. It currently uses shared API keys instead of per-user JWT, an in-memory per-process rate limiter, console logging without rotation, and no Dockerfile/CI/CD or TLS setup."
- **Why is the Category model scoring 1.0 on the test set?**
  > "Because `support_tickets_10k.csv` has very clean lexical separation across the 6 categories. I verified there is no train/test leakage—TF-IDF is fit only on the 80% train split—so 1.0 reflects the clean benchmark dataset, not a guarantee of 100% accuracy on noisy real-world text. That's also why the `0.65` confidence gates exist."
- **What would you change if you rebuilt or scaled it?**
  > "First, implement ADR 0005 per-user JWT + `bcrypt` authentication so `triggered_by` records individual users. Second, move rate limiting to Redis and add a PostgreSQL trigger on `ticket_events` if strict DB-level immutability is required. Third, containerize with Docker Compose and add a CI pipeline."

---

## 19. Practical Revision Sheet

- **Key Files:** `src/api/main.py`, `src/api/auth.py`, `src/api/routes/tickets.py`, `src/services/ticket_service.py`, `src/services/routing_service.py`, `src/services/prediction_service.py`, `src/services/llm_service.py`, `src/ml/preprocessing.py`, `src/ml/train.py`, `src/database/models.py`, `src/ui/app.py`, `src/ui/api_client.py`.
- **DB Tables (5):** `customers`, `tickets`, `ticket_messages`, `ticket_events`, `model_evaluations` (integer PKs, `RESTRICT` FKs, no `users`, no `closed_at`).
- **ML Config:** `support_tickets_10k.csv` (10,000 rows), 80/20 stratified split (`random_state=42`), TF-IDF (`ngram_range=(1,2)`, `max_features=5000`, `sublinear_tf=True`), 5-fold CV Macro-F1 selection, `LogisticRegression` selected for both Category (`1.0` test acc) and Priority (`0.96` test acc, `0.9603` Macro-F1).
- **Confidence Gates:** `0.65` independent gates (`TECHNICAL` department fallback, `MEDIUM` priority fallback, `requires_human_review=True`).
- **SLA Policy:** `CRITICAL` `1h/4h`, `HIGH` `4h/12h`, `MEDIUM` `12h/24h`, `LOW` `24h/48h`; `0.75` approaching ratio; frozen at `first_responded_at` & `resolved_at`.
- **Commands:**
  - `.\.venv\Scripts\python.exe -m alembic upgrade head`
  - `.\.venv\Scripts\python.exe -m src.database.seed`
  - `.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000`
  - `.\.venv\Scripts\python.exe -m streamlit run src/ui/app.py`
  - `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`
  - `npm run lint:md`

---

## 20. Final Interview Practice

### Spoken Architecture Script

> "The system has three decoupled layers. Streamlit handles the UI and talks to FastAPI only over HTTP JSON via `SupportAPIClient`. FastAPI handles routing, Pydantic validation, `X-API-Key` RBAC, and exception mapping. The service layer runs ML inference, confidence-gated routing, $O(1)$ dual-SLA calculation, and single-call LLM drafting, persisting everything atomically to PostgreSQL 16."

### Spoken ML Pipeline Script

> "We clean subject and description with a deterministic preprocessor shared between training and serving, split 80/20 stratified on category and priority, fit TF-IDF only on the training split, and benchmark four classifiers using 5-fold Stratified CV Macro-F1. Logistic Regression won both tasks, and at runtime we enforce independent `0.65` confidence gates with `TECHNICAL` and `MEDIUM` fallbacks."

### Spoken Database Script

> "We use five PostgreSQL 16 tables with integer primary keys and `ondelete='RESTRICT'` foreign keys: `customers`, `tickets`, `ticket_messages`, `ticket_events`, and `model_evaluations`. `tickets` holds materialized current state for fast queue queries, while `ticket_events` acts as an application-managed append-only audit trail."

### Self-Test Checklist (Explain Without Notes)

- [ ] Why independent `0.65` gates instead of one combined confidence score?
- [ ] How TF-IDF + 5-fold CV prevent data leakage?
- [ ] How Response and Resolution SLAs freeze and survive priority overrides?
- [ ] Difference between application-managed append-only `ticket_events` and DB-trigger immutability?
- [ ] How `LLMService` handles `OPENAI_API_KEY` absence, caching, and HITL safety?
- [ ] How `ADR 0006` UI isolation is implemented and verified?
