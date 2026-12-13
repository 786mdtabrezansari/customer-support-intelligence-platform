# Customer Support Intelligence Platform — Deployment & Operations Guide

**Document Version:** 1.0.0  
**Target Audience:** Developers, System Administrators, Technical Reviewers, Interviewers, Future Maintainers  
**Cross-References:** [BRD.md](BRD.md) | [SAD.md](SAD.md) | [ARCHITECTURE_AND_ML_GUIDE.md](ARCHITECTURE_AND_ML_GUIDE.md) | [ADR Index](adr/README.md) | [README.md](../README.md)

---

## 1. Document Overview

- **Purpose:** Provide a verified, Windows PowerShell-oriented operational runbook for configuring, initializing, running, verifying, troubleshooting, backing up, and safely shutting down the **Customer Support Intelligence Platform (CSIP)**.
- **Scope & Implementation Status:** Covers the currently implemented local/single-host runtime stack (PostgreSQL 16, Alembic, FastAPI/Uvicorn, Scikit-learn/Joblib artifacts, optional OpenAI LLM integration, and Streamlit UI). Containerization files (`Dockerfile`, `docker-compose.yml`), CI/CD pipelines, reverse-proxy/TLS configs, and centralized monitoring are **not currently implemented** in this repository and are clearly separated as manual practices or future improvements.

---

## 2. System Architecture for Operations

CSIP runs as three cooperating local processes/services:

1. **PostgreSQL 16 (`customer_support_pg16` on `localhost:5432`):** Stores `customers`, `tickets`, `ticket_messages`, `ticket_events`, and `model_evaluations`.
2. **FastAPI Backend (`127.0.0.1:8000`):** Loads serialized ML artifacts from `saved_models/` into memory at startup (`lifespan`), checks DB connectivity, serves `/health` and `/api/v1/*`, enforces `X-API-Key` RBAC, runs $O(1)$ dual-SLA calculations synchronously, and optionally calls OpenAI (`OPENAI_API_KEY`) or deterministic `template-fallback`.
3. **Streamlit Frontend (`localhost:8501`):** Serves the Public Customer Portal and Staff Console, communicating exclusively over HTTP JSON via `SupportAPIClient` (`httpx`) to `API_BASE_URL` (**ADR 0006**).

```mermaid
flowchart LR
    Browser[User / Staff Browser\nhttp://localhost:8501] -->|HTTP| Streamlit[Streamlit UI\nsrc/ui/app.py :8501]
    Streamlit -->|HTTP REST JSON\nAPI_BASE_URL| FastAPI[FastAPI + Uvicorn\nsrc.api.main:app :8000]
    FastAPI -->|psycopg2 Pool\npool_size=5, max_overflow=10| PG[(PostgreSQL 16\ncustomer_support_pg16 :5432)]
    FastAPI -->|Startup Load| Models[(saved_models/*.joblib\n+ model_metadata.json)]
    FastAPI -.->|Optional HTTPS JSON\nOPENAI_API_KEY| OpenAI[OpenAI Chat Completions]
```

---

## 3. System Requirements

- **Operating System:** Windows (PowerShell commands verified for Windows PowerShell 5.1+); compatible with Linux/macOS with standard venv activation adjustments.
- **Python Runtime:** `3.11+` (verified `.venv` runtime: `Python 3.11.9`).
- **Database:** PostgreSQL `16` (typically Docker container `customer_support_pg16` on port `5432`).
- **Pinned & Verified Packages (`.venv` / `requirements.txt`):**
  - Web & HTTP: `fastapi==0.165.0`, `uvicorn[standard]==0.55.0`, `httpx==0.29.0`, `pydantic-settings==2.16.3` (`pydantic==2.14.4` transitive).
  - Database & Migrations: `sqlalchemy==2.1.9`, `psycopg2-binary==2.9.13`, `alembic==1.20.1`.
  - ML & Data: `scikit-learn==1.9.1`, `pandas==3.1.1`, `numpy==2.4.6`, `scipy==1.17.1`, `joblib==1.6.0`.
  - UI & Charts: `streamlit==1.68.0`, `plotly==7.2.0`.
- **Network Ports (Default Local Setup):**
  - `5432`: PostgreSQL 16
  - `8000`: FastAPI / Uvicorn (`127.0.0.1`)
  - `8501`: Streamlit UI (`localhost`)

---

## 4. Project Directory Structure

```text
customer support intelligence platform/
├── .venv/                         # Existing Python 3.11.9 virtual environment
├── .env                           # Local runtime secrets & URLs (never commit)
├── .env.example                   # Safe template of environment variables
├── alembic.ini                    # Alembic config (DATABASE_URL injected via alembic/env.py)
├── alembic/
│   ├── env.py                     # Reads src.core.config.settings.DATABASE_URL
│   └── versions/
│       └── 0001_initial_initial_schema.py
├── data/
│   └── processed/
│       └── support_tickets_10k.csv
├── docs/                          # BRD, SAD, ADRs, Architecture/ML & Operations Guides
├── notebooks/                     # Offline exploration/training notebooks
├── requirements.txt               # Exact pinned package list
├── saved_models/                  # Pre-trained ML artifacts loaded at API startup
│   ├── category_model.joblib
│   ├── priority_model.joblib
│   ├── tfidf_vectorizer.joblib
│   └── model_metadata.json
├── src/
│   ├── api/                       # FastAPI app, auth, dependencies, exceptions, routes
│   ├── core/config.py             # Pydantic Settings loader & validators
│   ├── database/                  # SQLAlchemy 2.0-style models, session, repos, seed.py
│   ├── ml/                        # preprocessing.py, train.py
│   ├── schemas/                   # Pydantic v2 contracts
│   ├── services/                  # ticket_service, prediction_service, routing_service, llm_service
│   └── ui/                        # Streamlit app.py, api_client.py, state.py, components/
└── tests/                         # 22 unittest modules
```

---

## 5. Initial Environment Setup

If `.venv` already exists in the project root, activate it directly rather than recreating it:

```powershell
cd "c:\Users\Afroj\Downloads\customer support intelligence platform"
.\.venv\Scripts\Activate.ps1
```

If setting up from scratch on a clean machine:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Verify the Python interpreter and key packages without modifying anything:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import fastapi, sqlalchemy, alembic, sklearn, streamlit; print('OK')"
```

---

## 6. Environment Variables and Configuration

Loaded by `Settings` in `src/core/config.py` from OS environment variables and project-root `.env` (`case_sensitive=True`, `extra="ignore"`). Copy `.env.example` to `.env` before starting:

| Variable | Purpose | Required / Optional | Default | Example |
| --- | --- | --- | --- | --- |
| `APP_NAME` | Application display name | Optional | `Customer Support Intelligence Platform` | `Customer Support Intelligence Platform` |
| `APP_ENV` | Runtime environment label | Optional | `development` | `development` |
| `DATABASE_URL` | SQLAlchemy PostgreSQL/SQLite URL | **Required** (for PG16) | `postgresql+psycopg2://postgres:CHANGE_ME_LOCAL_PASSWORD@localhost:5432/support_intelligence` | `postgresql+psycopg2://DB_USER:YOUR_SECRET_HERE@localhost:5432/support_intelligence` |
| `SQLALCHEMY_ECHO` | Log SQL statements | Optional | `false` | `false` |
| `CONFIDENCE_THRESHOLD` | Independent ML confidence gate (`[0.0, 1.0]`) | Optional | `0.65` | `0.65` |
| `APPROACHING_SLA_RATIO` | Approaching-SLA threshold (`(0.0, 1.0)`) | Optional | `0.75` | `0.75` |
| `SAVED_MODELS_DIR` | Directory containing `.joblib` & metadata | Optional | `<BASE_DIR>/saved_models` | `saved_models` |
| `API_TITLE` | OpenAPI / Swagger title | Optional | `Customer Support Intelligence Platform API` | `Customer Support Intelligence Platform API` |
| `API_VERSION` | API semantic version | Optional | `1.0.0` | `1.0.0` |
| `API_PREFIX` | Versioned API route prefix | Optional | `/api/v1` | `/api/v1` |
| `API_BASE_URL` | FastAPI base URL used by Streamlit UI (`http`/`https`, no trailing `/`) | Optional | `http://127.0.0.1:8000` | `http://127.0.0.1:8000` |
| `CORS_ORIGINS` | Allowed browser origins (comma-separated or JSON list) | Optional | `["http://localhost:8501", "http://127.0.0.1:8501"]` | `http://localhost:8501,http://127.0.0.1:8501` |
| `API_TIMEOUT` | HTTP timeout seconds (`(0.0, 60.0]`) for LLM & UI client | Optional | `10.0` | `10.0` |
| `OPENAI_MODEL` | OpenAI chat model identifier | Optional | `gpt-4o-mini` | `gpt-4o-mini` |
| `OPENAI_API_KEY` | OpenAI key; blank enables deterministic `template-fallback` | Optional | `None` | `YOUR_OPENAI_KEY_HERE` |
| `AGENT_API_KEY` | Shared staff key for `AGENT` role (blank fails closed `401`) | **Required for Staff** | `None` | `YOUR_AGENT_KEY_HERE` |
| `SUPERVISOR_API_KEY` | Shared staff key for `SUPERVISOR` role (blank fails closed `401`) | **Required for Supervisor** | `None` | `YOUR_SUPERVISOR_KEY_HERE` |

---

## 7. PostgreSQL 16 Setup

1. **Provision / Start Container (`customer_support_pg16`):** If creating a fresh local PostgreSQL 16 Docker container:

   ```powershell
   docker run -d `
     --name customer_support_pg16 `
     -e POSTGRES_USER=<DB_USER> `
     -e POSTGRES_PASSWORD=<YOUR_DB_PASSWORD> `
     -e POSTGRES_DB=support_intelligence `
     -p 5432:5432 `
     postgres:16
   ```

   If the container already exists and is stopped, start the existing container (`docker start customer_support_pg16`) rather than recreating it.
2. **Verify Connectivity (Read-Only):**

   ```powershell
   .\.venv\Scripts\python.exe -c "from src.database.session import check_db_connection; print('DB connected:', check_db_connection())"
   ```

3. **Common Connection Failures:** Docker Desktop stopped, wrong password/user/DB name in `.env` `DATABASE_URL`, or port `5432` conflict.

---

## 8. Database Migration and Initialization

- **Important Distinction:** Starting FastAPI (`uvicorn`) checks DB connectivity (`SELECT 1`), **but does NOT create tables or run Alembic migrations automatically**.
- **Check Current Revision:**

  ```powershell
  .\.venv\Scripts\python.exe -m alembic current
  ```

- **Apply Schema Migrations (`alembic/versions/0001_initial_initial_schema.py`):**

  ```powershell
  .\.venv\Scripts\python.exe -m alembic upgrade head
  ```

- **Seed ML Benchmark Rows (`model_evaluations`, idempotent 8 rows: 4 Category + 4 Priority):**

  ```powershell
  .\.venv\Scripts\python.exe -m src.database.seed
  ```

---

## 9. Backend Deployment and Startup

- **Entrypoint:** `src.api.main:app` (`create_app()`).
- **PowerShell Startup Command (from project root):**

  ```powershell
  .\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
  ```

- **Endpoints:**
  - Health: `http://127.0.0.1:8000/health`
  - Swagger UI: `http://127.0.0.1:8000/docs`
  - ReDoc: `http://127.0.0.1:8000/redoc`
  - OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`
- **Startup Verification:**

  ```powershell
  Invoke-RestMethod http://127.0.0.1:8000/health
  ```

  Expect `status = "ok"`, `database_connected = True`, `models_loaded = True`.

---

## 10. Frontend Deployment and Startup

- **Entrypoint:** `src/ui/app.py` (communicates exclusively with FastAPI via `SupportAPIClient` targeting `API_BASE_URL`).
- **PowerShell Startup Command (separate terminal, after backend is up):**

  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run src/ui/app.py
  ```

- **Browser URL:** `http://localhost:8501`
- **Connectivity Notes:** Ensure `.env` `API_BASE_URL` matches the running FastAPI URL (`http://127.0.0.1:8000`) and `CORS_ORIGINS` includes `http://localhost:8501`.

---

## 11. ML Model Artifacts and Runtime

- **Required Directory & Files (`SAVED_MODELS_DIR`, default `saved_models/`):**
  - `tfidf_vectorizer.joblib`
  - `category_model.joblib`
  - `priority_model.joblib`
  - `model_metadata.json` (optional for inference, used for metadata/threshold alignment)
- **Loading Behavior:** `PredictionService.load_models()` warms artifacts once during FastAPI `lifespan` startup using a threading lock. If any `.joblib` artifact is missing or corrupt, `lifespan` logs a warning, startup continues, and `/health` reports `status="degraded"` with `models_loaded=false`.
- **Recovery / Regeneration (Offline CLI Only):**

  ```powershell
  .\.venv\Scripts\python.exe -m src.ml.train
  .\.venv\Scripts\python.exe -m src.database.seed
  ```

---

## 12. LLM Service Operations

- **Configuration:** `OPENAI_MODEL` (default `gpt-4o-mini`), `OPENAI_API_KEY` (optional), `API_TIMEOUT` (default `10.0` seconds).
- **Fallback & Caching:** If `OPENAI_API_KEY` is blank/unset or an OpenAI HTTP/JSON error occurs, `LLMService` automatically returns a deterministic `template-fallback` summary and SLA-aligned reply draft. Subsequent calls without `force_regenerate=true` reuse persisted `llm_summary` and `suggested_response` (`source="cached"`, `model_used="cached-draft"`).
- **Human-in-the-Loop Guarantee:** AI-generated drafts are **never** automatically sent to customers; staff must explicitly review and submit replies in the Agent Workbench.

---

## 13. Security Operations

- **Staff Authentication:** Protected routes require `X-API-Key` matched in constant time (`hmac.compare_digest()`) against `AGENT_API_KEY` and `SUPERVISOR_API_KEY`. Blank or missing keys fail closed with `401 Unauthorized`. Keep `AGENT_API_KEY` and `SUPERVISOR_API_KEY` distinct and never commit `.env`.
- **RBAC Boundaries:** `SUPERVISOR` is required (`403` for `AGENT`) for `priority_override` on `POST /api/v1/tickets`, `POST /assign`, `PATCH /priority`, and `new_priority` on `POST /escalate`.
- **Public Lookup Controls:** `POST /api/v1/tickets/status` enforces constant-time email matching, uniform `404` anti-enumeration responses, sanitized output, and an in-memory per-process `SlidingWindowRateLimiter` (`10` requests / `60s` per client IP returning `429` + `Retry-After`).
- **Operational Limitations:** Shared API keys (no per-user accounts/JWT yet) and per-process rate limiting (resets on restart).

---

## 14. Health Checks and Verification

- **Implemented Automated Checks:**
  - `GET /health` reports `database_connected` (`SELECT 1`) and `models_loaded` (`PredictionService._is_loaded`).
  - Streamlit sidebar displays live backend health via `format_health_summary()`.
- **Recommended Manual Verification Checklist:**
  1. Python & imports: `.\.venv\Scripts\python.exe --version`
  2. PostgreSQL reachability: `check_db_connection()` returns `True`
  3. Alembic state: `.\.venv\Scripts\python.exe -m alembic current` shows `0001_initial (head)`
  4. FastAPI health: `Invoke-RestMethod http://127.0.0.1:8000/health` returns `status: ok`
  5. Streamlit UI: `http://localhost:8501` loads and sidebar shows `API Online`
  6. Test suite (non-destructive unit/API checks): `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`

---

## 15. Logging and Monitoring

- **Implemented Logging:** Standard Python `logging` (`logging.getLogger(__name__)`) in `src/api/main.py` and `src/services/llm_service.py`, plus Uvicorn/Streamlit console stdout/stderr logs.
- **Limitations:** No persistent log files, log rotation, Prometheus/OpenTelemetry metrics, or external alerting are implemented. Inspect terminal/daemon logs directly during local operation.

---

## 16. Backup and Recovery

CSIP does not include automated backup scripts; use standard manual PostgreSQL and file backups:

- **PostgreSQL Logical Backup (Safe Read-Only Export):**

  ```powershell
  docker exec customer_support_pg16 pg_dump -U <DB_USER> -d support_intelligence -F c -f /tmp/csip_backup.dump
  docker cp customer_support_pg16:/tmp/csip_backup.dump .\csip_backup.dump
  ```

- **ML Artifacts & Config Backup:** Back up `saved_models/` and `.env` (stored securely outside version control).
- **Destructive Restoration Warning:** Database restoration (`pg_restore --clean`) overwrites existing data and **must only be performed during an authorized maintenance window using a verified backup**:

  ```powershell
  # MAINTENANCE WINDOW ONLY — DESTRUCTIVE OVERWRITE
  docker cp .\csip_backup.dump customer_support_pg16:/tmp/csip_backup.dump
  docker exec customer_support_pg16 pg_restore -U <DB_USER> -d support_intelligence --clean --if-exists /tmp/csip_backup.dump
  ```

---

## 17. Troubleshooting Guide

| Problem | Likely Cause | Verification | Safe Resolution |
| --- | --- | --- | --- |
| PostgreSQL connection refused | Docker Desktop or `customer_support_pg16` stopped | `docker ps -a --filter name=customer_support_pg16` | Start Docker Desktop, then `docker start customer_support_pg16` |
| Incorrect DB credentials | `.env` `DATABASE_URL` mismatch | `check_db_connection()` returns `False` | Fix `DATABASE_URL` in `.env` without exposing secrets |
| Missing/invalid env vars | `.env` missing or invalid URL/range | Settings `ValidationError` on import | Copy `.env.example` to `.env` and set valid values |
| Alembic migration mismatch | Schema not upgraded to head | `.\.venv\Scripts\python.exe -m alembic current` | Run `.\.venv\Scripts\python.exe -m alembic upgrade head` |
| Backend startup failure / Port in use | Port `8000` already bound or wrong CWD | `Get-NetTCPConnection -LocalPort 8000` | Run from project root or stop conflicting process on `8000` |
| Streamlit cannot connect to API | FastAPI down or `API_BASE_URL` mismatch | `Invoke-RestMethod http://127.0.0.1:8000/health` | Start FastAPI first and verify `.env` `API_BASE_URL` |
| Missing/corrupt ML artifacts | `saved_models/*.joblib` missing | `/health` shows `models_loaded: false` | Restore `saved_models/` or run `python -m src.ml.train` + `seed` |
| OpenAI API failure | Blank/invalid `OPENAI_API_KEY` or timeout | `/summarize` returns `source: "fallback"` | Verify `OPENAI_API_KEY` / `API_TIMEOUT`, or rely on `template-fallback` |
| `401 Unauthorized` | Missing/wrong `X-API-Key` or blank server keys | Check `.env` `AGENT_API_KEY`/`SUPERVISOR_API_KEY` set | Supply valid key; restart FastAPI if `.env` changed |
| `403 Forbidden` | `AGENT` attempting `SUPERVISOR`-only action | Check role/endpoint RBAC | Use `SUPERVISOR_API_KEY` for assign/priority-override actions |

---

## 18. Maintenance Procedures

- **Dependencies:** Keep versions aligned with `requirements.txt`; test with `unittest` after any change.
- **Database:** Author schema changes as Alembic revisions (`alembic revision --autogenerate`) and inspect before applying `alembic upgrade head`.
- **ML Artifacts:** Retrain offline (`python -m src.ml.train`), re-seed `model_evaluations` (`python -m src.database.seed`), and restart FastAPI so `PredictionService.load_models()` reloads updated `.joblib` files.
- **Configuration:** Update `.env.example` whenever new `Settings` fields are added; restart FastAPI/Streamlit to pick up `.env` changes.

---

## 19. Shutdown and Restart Procedures

- **Safe Shutdown Order:**
  1. Stop Streamlit (`Ctrl+C` in its terminal or stop its daemon task) so no new UI requests hit the API.
  2. Stop FastAPI (`Ctrl+C` or `Stop-Process`) so in-flight requests drain cleanly.
  3. Leave `customer_support_pg16` running for persistence, or stop cleanly via `docker stop customer_support_pg16` if shutting down the host.
- **Safe Startup / Restart Order:**
  1. Ensure PostgreSQL 16 (`customer_support_pg16`) is running and reachable.
  2. Start FastAPI (`uvicorn`) and verify `GET /health` returns `status: "ok"`.
  3. Start Streamlit (`streamlit run src/ui/app.py`) and verify `http://localhost:8501`.

---

## 20. Deployment Limitations and Future Improvements

- **Implemented Today:** Local/single-host Windows PowerShell operation of PostgreSQL 16 (Docker), FastAPI/Uvicorn, and Streamlit.
- **Not Implemented in Repository:** `Dockerfile`, `docker-compose.yml`, CI/CD workflows, reverse proxy (Nginx/Caddy), TLS termination, multi-worker Redis rate limiting, centralized log aggregation, and automated DB backup jobs.
- **Future Improvements:** Containerization (`Dockerfile` + Compose), per-user JWT + `bcrypt` auth (**ADR 0005**), Redis rate limiting & optional breach webhooks (**ADR 0003**), and optional React/Next.js SPA (**ADR 0006**).

---

## 21. Operational Command Reference

| Operation | Command (Windows PowerShell) | Purpose |
| --- | --- | --- |
| Activate `.venv` | `.\.venv\Scripts\Activate.ps1` | Activate project Python 3.11.9 environment |
| Start PG16 container | `docker start customer_support_pg16` | Start existing PostgreSQL 16 container |
| Check DB connection | `.\.venv\Scripts\python.exe -c "from src.database.session import check_db_connection; print(check_db_connection())"` | Verify PostgreSQL reachability |
| Check migration state | `.\.venv\Scripts\python.exe -m alembic current` | Inspect applied Alembic revision |
| Apply migrations | `.\.venv\Scripts\python.exe -m alembic upgrade head` | Upgrade DB schema to latest head |
| Seed ML benchmarks | `.\.venv\Scripts\python.exe -m src.database.seed` | Idempotently seed 8 `model_evaluations` rows |
| Retrain ML models | `.\.venv\Scripts\python.exe -m src.ml.train` | Regenerate `saved_models/` artifacts |
| Start FastAPI backend | `.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000` | Launch REST API server on `:8000` |
| Start Streamlit UI | `.\.venv\Scripts\python.exe -m streamlit run src/ui/app.py` | Launch frontend UI on `:8501` |
| Check API health | `Invoke-RestMethod http://127.0.0.1:8000/health` | Verify DB and ML warmup status |
| Run unit/UI tests | `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` | Execute `unittest` test suite |

---

## 22. Related Documentation

- [Business Requirements Document (BRD)](BRD.md)
- [System Architecture Document (SAD)](SAD.md)
- [Architecture & Machine Learning Guide](ARCHITECTURE_AND_ML_GUIDE.md)
- [Architecture Decision Records (ADRs 0001–0007)](adr/README.md)
- [Project README](../README.md)

---
*End of Deployment & Operations Guide v1.0.0.*
