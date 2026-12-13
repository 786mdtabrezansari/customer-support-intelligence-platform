# Customer Support Intelligence Platform

Production-style multi-channel customer support triage, operations, and analytics platform built with **FastAPI**, **PostgreSQL 16**, **SQLAlchemy 2.0-style ORM**, **Scikit-learn**, **single-call SLA-aware LLM drafting**, and a **REST-isolated Streamlit UI**.

---

## Overview

Support desks face manual triage latency, subjective prioritization, reactive SLA tracking, and slow thread comprehension. The **Customer Support Intelligence Platform (CSIP)** addresses these bottlenecks with:

- **Automated ML Triage & Independent Confidence Gates:** Classifies ticket **Category** (6 classes) and **Priority** (4 classes) via TF-IDF + benchmarked Scikit-learn classifiers, enforcing independent `0.65` confidence thresholds with fail-closed fallbacks (`TECHNICAL` department, `MEDIUM` priority) and human-review flagging.
- **Query-Driven $O(1)$ Dual SLA Engine:** Computes First Response and Resolution SLA deadlines and live compliance states (`ON_TRACK`, `APPROACHING_DEADLINE`, `BREACHED`) synchronously on query without Celery or Redis.
- **Human-in-the-Loop (HITL) LLM Assistant:** Generates concise 2-sentence summaries, SLA urgency banners, and editable reply drafts via a single OpenAI JSON-mode call (with deterministic offline `template-fallback` and DB caching), never auto-sending customer replies.
- **Role-Separated UI & Audit Trail:** Separates a public **Customer Portal** (ticket submission and sanitized status lookup) from an `X-API-Key`-authenticated **Staff Console** (`AGENT` and `SUPERVISOR`) backed by an application-managed append-only `ticket_events` audit trail.

---

## Key Features

- **Multi-Channel Ticket Intake (`POST /api/v1/tickets`):** Accepts `WEB`, `EMAIL`, `CHAT`, and `WHATSAPP` tickets, assigns `CS-XXXXX` tracking IDs, runs ML triage, and initializes dual SLAs atomically.
- **Sanitized Public Status Lookup (`POST /api/v1/tickets/status`):** Requires `{ticket_number, customer_email}` with constant-time email matching, uniform `404` anti-enumeration responses, and per-process sliding-window `429` rate limiting.
- **Deterministic Department Routing:** Maps high-confidence categories to `PAYMENTS`, `LOGISTICS`, `ACCOUNTS`, and `TECHNICAL` (falling back to `TECHNICAL` below `0.65`).
- **ML-Based Priority Prediction & Supervisor Override:** Predicts `CRITICAL`, `HIGH`, `MEDIUM`, or `LOW` (falling back to `MEDIUM` below `0.65`), with manual priority overrides restricted to `SUPERVISOR`.
- **Full Ticket Lifecycle & `409` Terminal Protection:** Supports `OPEN`, `ASSIGNED`, `IN_PROGRESS`, `ESCALATED`, `RESOLVED`, and `CLOSED`, freezing Response SLA on first reply and Resolution SLA on resolution, and rejecting mutations on `CLOSED` tickets with `409 Conflict`.
- **Operational & MTTR Analytics (`GET /api/v1/analytics/summary`):** Tracks live SLA health, distributions by category/priority/department/status, and Mean Time to Resolution (overall, by category, and by department).
- **Decoupled Streamlit UI (`src/ui/`):** Enforces **ADR 0006** REST-only isolation via `SupportAPIClient` (`httpx`), with zero direct imports of `src.database`, `src.services`, or `src.ml`.

---

## System Architecture

```mermaid
%%{init: {'flowchart': {'wrappingWidth': 450, 'subGraphTitleMargin': {'top': 8, 'bottom': 18}}}}%%
flowchart TD
    subgraph UI["Streamlit Frontend (:8501) — ADR 0006 REST-Only"]
        Portal[Public Customer Portal\nSubmit Ticket & Track Status]
        Staff[Staff Console\nKPI Header, Workbench, Benchmarks, Analytics]
        Client[SupportAPIClient\nhttpx JSON Client]
        Portal --> Client
        Staff --> Client
    end

    subgraph API["FastAPI Backend (:8000)"]
        Gateway[create_app & lifespan\nsrc/api/main.py]
        Auth[X-API-Key Auth & RBAC\nActorContext + require_roles]
        Limiter[SlidingWindowRateLimiter\n10 req / 60s on /tickets/status]
        Routers[Routers: health, tickets, ml, llm, analytics]
        Gateway --> Routers
        Routers --> Auth & Limiter
    end

    subgraph Core["Services & ML Layer"]
        TicketSvc[TicketService\nLifecycle, Lookup, MTTR]
        PredSvc[PredictionService\nIn-Memory ML Inference]
        RouteSvc[RoutingService\n0.65 Gates + O1 Dual SLA]
        LLMSvc[LLMService\nSingle-Call + Fallback + Cache]
        TicketSvc --> PredSvc & RouteSvc
        PredSvc --> RouteSvc
    end

    subgraph Data["Persistence & Artifacts"]
        PG[(PostgreSQL 16\ncustomers, tickets, ticket_messages,\nticket_events, model_evaluations)]
        Models[(saved_models/\ntfidf, category, priority, metadata)]
        OpenAI[OpenAI Chat Completions API\nOptional]
    end

    Client -->|HTTP /health & /api/v1/*| Gateway
    Routers --> TicketSvc & PredSvc & LLMSvc
    TicketSvc --> PG
    LLMSvc --> PG
    LLMSvc -.->|HTTPS JSON| OpenAI
    PredSvc --> Models
```

---

## Technology Stack

| Layer | Technology | Version / Notes |
| :--- | :--- | :--- |
| **Language** | Python | `3.11.9` (`.venv`) |
| **API Framework** | `fastapi` / `uvicorn[standard]` | `0.165.0` / `0.55.0` |
| **Validation & Config** | `pydantic` / `pydantic-settings` | `2.14.4` (transitive) / `2.16.3` |
| **Database & ORM** | PostgreSQL `16` / `sqlalchemy` / `psycopg2-binary` / `alembic` | `2.1.9` (2.0-style ORM) / `2.9.13` / `1.20.1` |
| **ML & Data** | `scikit-learn` / `pandas` / `numpy` / `scipy` / `joblib` | `1.9.1` / `3.1.1` / `2.4.6` / `1.17.1` / `1.6.0` |
| **HTTP Client** | `httpx` | `0.29.0` (OpenAI calls & `SupportAPIClient`) |
| **Frontend UI** | `streamlit` / `plotly` | `1.68.0` / `7.2.0` |
| **Testing** | Python `unittest` | Standard library (`3.11.9`; `pytest` not used) |

---

## Machine Learning Pipeline

- **Dataset & Preprocessing:** `data/processed/support_tickets_10k.csv` (`10,000` rows) cleaned deterministically via `clean_ticket_text()` in `src/ml/preprocessing.py` (normalizes order/transaction IDs, currency figures, and common shorthand).
- **Split & Feature Extraction:** Reproducible `80/20` stratified split (`train_rows=8000`, `test_rows=2000`, `random_state=42`) on `category__priority`. `TfidfVectorizer` (`ngram_range=(1, 2)`, `max_features=5000`, `sublinear_tf=True`) is fit strictly on the 80% training split to prevent test leakage.
- **Candidate Models & Selection:** Benchmarks `LogisticRegression`, `MultinomialNB`, `CalibratedLinearSVC`, and `RandomForest` independently for **Category** (6 classes) and **Priority** (4 classes). Winning models are selected strictly by 5-fold Stratified CV **Macro-F1** inside the training split (with insertion-order tie-breaking in `build_candidate_models()`); held-out test metrics are final evaluation results only and do not select the model.
- **Confidence Gates & Fallbacks (`0.65`):** `category_confidence < 0.65` routes to `TECHNICAL`; `priority_confidence < 0.65` (without Supervisor override) falls back to `MEDIUM`; either sets `requires_human_review = True`.
- **Persisted Artifacts (`saved_models/`):** `tfidf_vectorizer.joblib`, `category_model.joblib`, `priority_model.joblib`, and `model_metadata.json`.

### Held-Out Test Evaluation (`2,000`-row test split, `saved_models/model_metadata.json`)

| Task | Model | 5-Fold CV Macro-F1 | Test Accuracy | Test Macro-F1 | Selected |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Category** | `LogisticRegression` | `1.0000` | `1.0000` | `1.0000` | **Yes** |
| **Category** | `MultinomialNB` | `1.0000` | `1.0000` | `1.0000` | No |
| **Category** | `CalibratedLinearSVC` | `1.0000` | `1.0000` | `1.0000` | No |
| **Category** | `RandomForest` | `1.0000` | `1.0000` | `1.0000` | No |
| **Priority** | `LogisticRegression` | `0.9562` | `0.9600` | `0.9603` | **Yes** |
| **Priority** | `CalibratedLinearSVC` | `0.9562` | `0.9600` | `0.9603` | No |
| **Priority** | `MultinomialNB` | `0.9560` | `0.9600` | `0.9603` | No |
| **Priority** | `RandomForest` | `0.9521` | `0.9580` | `0.9583` | No |

*(Note: Metrics above reflect final evaluation on the held-out `support_tickets_10k.csv` test split, not production generalization guarantees.)*

---

## SLA Policy

SLA deadlines and live status (`ON_TRACK` `< 75%`, `APPROACHING_DEADLINE` `75%–<100%`, `BREACHED` `>= 100%`) are computed dynamically on query in $O(1)$ time without background brokers:

| Priority | First Response SLA | Resolution SLA |
| :--- | :---: | :---: |
| `CRITICAL` | 1 hour | 4 hours |
| `HIGH` | 4 hours | 12 hours |
| `MEDIUM` | 12 hours | 24 hours |
| `LOW` | 24 hours | 48 hours |

Response SLA freezes permanently at `first_responded_at` (first `AGENT` reply), and Resolution SLA freezes permanently at `resolved_at` (`RESOLVED`).

---

## Project Structure

```text
.
├── alembic/
│   ├── env.py
│   └── versions/0001_initial_initial_schema.py
├── data/processed/support_tickets_10k.csv
├── docs/
│   ├── adr/                         # ADRs 0001–0007 & index
│   ├── ARCHITECTURE_AND_ML_GUIDE.md
│   ├── BRD.md
│   ├── DEPLOYMENT_AND_OPERATIONS_GUIDE.md
│   ├── INTERVIEW_PREPARATION_GUIDE.md
│   ├── PHASE_7_5_1..4_COMPLETION_RECORD.md
│   └── SAD.md
├── notebooks/                       # Offline preprocessing & exploration notebooks
├── saved_models/                    # Serialized .joblib artifacts & model_metadata.json
├── src/
│   ├── api/                         # FastAPI app, auth, dependencies, exceptions, routes
│   ├── core/config.py               # Pydantic Settings loader
│   ├── database/                    # SQLAlchemy models, session, repositories, seed.py
│   ├── ml/                          # preprocessing.py & train.py
│   ├── schemas/                     # Pydantic v2 request/response contracts
│   ├── services/                    # TicketService, PredictionService, RoutingService, LLMService
│   └── ui/                          # Streamlit Customer Portal & Staff Console
├── tests/                           # 22 unittest modules
├── .env.example
├── .markdownlint.json
├── alembic.ini
├── package.json
└── requirements.txt
```

---

## Prerequisites

- **Python:** `3.11.9` (`.venv` in project root)
- **Database:** PostgreSQL `16` (e.g., Docker container `customer_support_pg16` on `localhost:5432`)
- **Dependencies:** Pinned in [requirements.txt](requirements.txt)

---

## Installation and Setup

Run the following commands from the project root in **Windows PowerShell**:

1. **Clone the repository and activate the virtual environment (or create it if missing):**

   ```powershell
   git clone https://github.com/786mdtabrezansari/customer-support-intelligence-platform.git
   cd customer-support-intelligence-platform
   git checkout development
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment variables:** Copy `.env.example` to `.env` and set your local values (never commit `.env` or real secrets):

   ```powershell
   Copy-Item .env.example .env
   ```

   Required / key variables in `.env`:
   - `DATABASE_URL=postgresql+psycopg2://<DB_USER>:<YOUR_DB_PASSWORD>@localhost:5432/support_intelligence`
   - `AGENT_API_KEY=<YOUR_AGENT_API_KEY>`
   - `SUPERVISOR_API_KEY=<YOUR_SUPERVISOR_API_KEY>`
   - `API_BASE_URL=http://127.0.0.1:8000`
   - `OPENAI_API_KEY=` (leave blank to use deterministic `template-fallback`)

3. **Start PostgreSQL 16 and apply migrations + benchmark seed:**
   *(Application startup checks DB connectivity via `SELECT 1` and does **not** automatically run migrations.)*

   ```powershell
   docker run -d --name customer_support_pg16 -e POSTGRES_USER=<DB_USER> -e POSTGRES_PASSWORD=<YOUR_DB_PASSWORD> -e POSTGRES_DB=support_intelligence -p 5432:5432 postgres:16
   .\.venv\Scripts\python.exe -m alembic upgrade head
   .\.venv\Scripts\python.exe -m src.database.seed
   ```

---

## Running the Application

Start the backend and frontend in two separate PowerShell terminals from the project root:

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Streamlit Frontend (`http://localhost:8501`):**

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/ui/app.py
```

---

## API Documentation

- **API Base Path:** `/api/v1` (plus root `/health`)
- **Interactive Docs:** Swagger UI (`http://127.0.0.1:8000/docs`), ReDoc (`http://127.0.0.1:8000/redoc`), OpenAPI JSON (`http://127.0.0.1:8000/openapi.json`)

| Method | Endpoint | Auth / Role | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Public | PostgreSQL & ML model readiness (`ok` / `degraded`) |
| `POST` | `/api/v1/tickets` | Public (`priority_override` = **Supervisor**) | Create ticket, run ML triage & dual SLA setup (`201`) |
| `POST` | `/api/v1/tickets/status` | Public (`429` rate-limited) | Sanitized customer lookup (`404` on miss/mismatch) |
| `GET` | `/api/v1/tickets` | `AGENT` \| `SUPERVISOR` | Paginated ticket queue with filters & live SLA |
| `GET` | `/api/v1/tickets/{ticket_identifier}` | `AGENT` \| `SUPERVISOR` | Full ticket detail, messages, audit events & SLA |
| `POST` | `/api/v1/tickets/{ticket_identifier}/assign` | **Supervisor** only | Assign active ticket to an agent |
| `POST` | `/api/v1/tickets/{ticket_identifier}/reply` | `AGENT` \| `SUPERVISOR` | Post `AGENT` reply; freeze Response SLA on 1st reply |
| `PATCH` | `/api/v1/tickets/{ticket_identifier}/priority` | **Supervisor** only | Override priority with SLA freeze preservation |
| `POST` | `/api/v1/tickets/{ticket_identifier}/escalate` | `AGENT` \| `SUPERVISOR` (`new_priority` = **Supervisor**) | Escalate active ticket (`ESCALATED`) |
| `POST` | `/api/v1/tickets/{ticket_identifier}/resolve` | `AGENT` \| `SUPERVISOR` | Resolve ticket (`RESOLVED`) and freeze Resolution SLA |
| `POST` | `/api/v1/tickets/{ticket_identifier}/close` | `AGENT` \| `SUPERVISOR` | Close `RESOLVED` ticket (`CLOSED`) |
| `POST` | `/api/v1/tickets/{ticket_identifier}/summarize` | `AGENT` \| `SUPERVISOR` | Single-call SLA-aware summary & draft reply |
| `POST` | `/api/v1/ml/predict` | `AGENT` \| `SUPERVISOR` | Read-only ML classification & routing preview |
| `GET` | `/api/v1/ml/benchmarks` | `AGENT` \| `SUPERVISOR` | Persisted Category & Priority model benchmarks |
| `GET` | `/api/v1/analytics/summary` | `AGENT` \| `SUPERVISOR` | Queue counts, live SLA counts & MTTR metrics |

---

## Security

- **Staff Authentication (`X-API-Key`):** Validated server-side in constant time via `hmac.compare_digest()` against `AGENT_API_KEY` and `SUPERVISOR_API_KEY` (`401 Unauthorized` when missing, invalid, or unconfigured).
- **Role-Based Access Control:** `ActorContext` + `require_roles()` restrict `priority_override` on ticket intake, `/assign`, `/priority`, and `new_priority` on `/escalate` to `SUPERVISOR` (`403 Forbidden` for `AGENT`).
- **Public Lookup Protection:** `POST /api/v1/tickets/status` uses uniform `404` responses and an in-memory `SlidingWindowRateLimiter` (`10` requests / `60s` per client IP returning `429` + `Retry-After`).
- **Secret Hygiene:** Never commit `.env` or share API keys; UI staff credentials reside only in server-side `st.session_state` and are cleared on sign-out.

---

## LLM Integration

- **Single-Call Architecture (`src/services/llm_service.py`):** Calls OpenAI Chat Completions in JSON mode (`OPENAI_MODEL`, default `gpt-4o-mini`) with ticket text and SLA deadlines—no autonomous agent loops.
- **Fallback & Caching:** Automatically uses deterministic `template-fallback` when `OPENAI_API_KEY` is blank or unavailable, and reuses persisted summaries (`source="cached"`, `model_used="cached-draft"`) unless `force_regenerate=true`.
- **Human-in-the-Loop:** AI drafts are never auto-sent; agents must explicitly review/edit and submit replies in the Agent Workbench.

---

## Testing

Automated tests use Python's standard-library **`unittest`** runner across 22 modules in `tests/`:

- **Run full test suite:**

  ```powershell
  .\.venv\Scripts\python.exe -m unittest discover -s tests -v
  ```

- **Test Categories:** Core config & schemas (`test_config.py`, `test_schemas.py`), routing/SLA & ML/LLM services (`test_routing_service.py`, `test_prediction_service.py`, `test_llm_service.py`), database & ticket lifecycle (`test_database_*.py`, `test_ticket_service.py`), FastAPI auth/routes/PG16 E2E (`test_api_auth.py`, `test_api_routes.py`, `test_api_e2e_postgres.py`), and Streamlit UI `AppTest` + `httpx.MockTransport` + ADR 0006 isolation (`tests/test_ui_*.py`).

- **Documentation Lint Check (`markdownlint-cli`):**

  ```powershell
  npm run lint:md
  ```

---

## Operational Documentation

- [Deployment & Operations Guide](docs/DEPLOYMENT_AND_OPERATIONS_GUIDE.md)
- [Architecture & Machine Learning Guide](docs/ARCHITECTURE_AND_ML_GUIDE.md)
- [Interview Preparation Guide](docs/INTERVIEW_PREPARATION_GUIDE.md)
- [Business Requirements Document (BRD)](docs/BRD.md)
- [System Architecture Document (SAD)](docs/SAD.md)
- [Architecture Decision Records (ADRs 0001–0007)](docs/adr/README.md)

---

## Limitations and Future Improvements

- **Current Limitations:**
  - Interim shared `AGENT_API_KEY` / `SUPERVISOR_API_KEY` instead of per-user accounts/JWT.
  - Per-process in-memory rate limiter on `/api/v1/tickets/status` (resets on restart, not shared across workers).
  - Application-managed append-only `ticket_events` audit trail without database-level triggers against privileged direct SQL.
  - No `closed_at` column on `tickets` (closure tracked via `updated_at` and `CLOSED` audit event).
  - No `Dockerfile`, `docker-compose.yml`, CI/CD, reverse proxy, TLS termination, automated backups, log rotation, or centralized monitoring in the repository.
- **Future Improvements:** Per-user `users` table + JWT/`bcrypt` (**ADR 0005**), Redis distributed rate limiting & optional breach webhook workers (**ADR 0003**), DB-level audit triggers / `closed_at` migration if needed, containerization + CI/CD, and optional React/Next.js SPA (**ADR 0006**).
