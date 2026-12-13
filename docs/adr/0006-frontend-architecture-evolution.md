# ADR 0006: Frontend Architecture Evolution (Streamlit for MVP to React Modernization)

## Status

Status: **Accepted**

## Context

The platform requires an intuitive, interactive user interface supporting three workflows:

1. **Customer Portal:** Submitting support inquiries and reviewing status.
2. **Agent Operations Workbench:** Sorting prioritized queues, reviewing AI classification cards, and taking actions (assign, reply, escalate, resolve).
3. **Managerial Analytics Dashboard:** Visualizing ticket distribution charts, SLA compliance rates, and agent metrics.

The primary engineering focus of this project is demonstrating advanced Python backend, database architecture, ML pipeline, and asynchronous system design. We evaluated frontend strategy across development phases:

- **Option 1 (Full-Stack React/TypeScript from Day 1):** High initial frontend overhead diverting time from backend, database, and ML architecture.
- **Option 2 (Server-Side Jinja2 Templates):** Tightly couples HTML rendering to the backend process; clunky for real-time dashboards and interactive ML visualizations.
- **Option 3 (Phased Evolution with Decoupled REST Client):** Build an immediate, high-fidelity UI using **Streamlit** that communicates purely via the `/api/v1/` REST endpoints, while preserving a clean separation that allows a React/Next.js frontend to be introduced seamlessly in a subsequent phase.

## Decision

We adopt **Option 3: Phased Frontend Evolution**, starting with **Streamlit** for rapid internal operational tooling, strictly communicating with the FastAPI backend over HTTP REST APIs.

```text
       ┌───────────────────────────────┐
       │   Streamlit Frontend (v1)     │  <-- Fast Python-native dashboard & workbench
       └──────────────┬────────────────┘
                      │ HTTP REST JSON
                      ▼
       ┌───────────────────────────────┐
       │     FastAPI REST Gateway      │  <-- Clean, versioned contracts (/api/v1/)
       └──────────────▲────────────────┘
                      │ HTTP REST JSON
       ┌──────────────┴────────────────┐
       │    React / Next.js SPA (v2)   │  <-- Future full-stack showcase
       └───────────────────────────────┘
```

### Rationale

1. **Architectural Decoupling via REST Contracts:** The Streamlit app does not directly import SQLAlchemy models or internal service classes. It operates strictly as an external API consumer using a Python `httpx`/`requests` client. This enforces clean boundary testing of all REST endpoints.
2. **Accelerated Time-to-Working-Product:** Streamlit provides native interactive widgets (dataframes, charts via Plotly/Altair, real-time metrics, editable text areas) out of the box, allowing full focus on the core differentiator: the Python backend, Celery SLA engine, and ML pipelines.
3. **Seamless Future Migration Path:** Because all business logic, authorization, and data validation reside behind the FastAPI gateway, replacing or augmenting Streamlit with a modern React or Next.js SPA requires zero backend refactoring.

## Consequences

### Positive

- Functional, visually compelling agent workbench and analytics dashboard delivered rapidly.
- Validates the complete REST API surface through automated client calls.
- Leverages the developer's existing Python, Pandas, and Streamlit strengths before expanding into full-stack TypeScript/React.

### Negative

- Streamlit's execution model reruns the script on widget interactions, requiring session state management (`st.session_state`) for authentication tokens and active ticket contexts.
- Less customizable for complex client-side animations compared to a native React SPA.

## Evolutionary Path

Once the Python backend, PostgreSQL models, Celery tasks, and ML pipeline are fully stabilized and tested, a dedicated `frontend-react/` directory can be created to consume the exact same OpenAPI `/api/v1/` endpoints without altering backend code.

## Implementation Alignment

- **Streamlit Frontend Implemented:** The decoupled Streamlit v1 frontend (`src/ui/app.py` and `src/ui/components/`) is **already implemented and operational** (Phases 7.1–7.5 complete). It is not pending future work.
- **Strict REST Isolation Enforced:** All frontend-to-backend communication flows through `SupportAPIClient` (`httpx` in `src/ui/api_client.py`) targeting `API_BASE_URL` over `/health` and `/api/v1/*`. Clean-subprocess isolation tests in `tests/test_ui_api_client.py` enforce zero imports of `src.database`, `src.services`, or `src.ml` inside `src/ui/`.
- **Implemented UI Surfaces:**
  1. **Public Customer Portal (`src/ui/components/customer_portal.py`):** Unauthenticated **Submit Ticket** (`POST /api/v1/tickets`, no `priority_override`) and **Track Ticket Status** (`POST /api/v1/tickets/status`, sanitized response, neutral `404`, `429` `Retry-After` handling).
  2. **Authenticated Staff Console (`src/ui/components/sidebar.py`, `kpi_header.py`, `agent_workbench.py`, `model_benchmarks.py`, `operational_analytics.py`):** Role-aware navigation, 6 live KPI cards, prioritized Agent Workbench (queue filters, detail inspector, HITL LLM summary/drafting, Agent & Supervisor lifecycle actions), Model Benchmarks (4-model Category/Priority comparison + confusion matrices), and Operational Analytics (distributions, live SLA health, and MTTR by category/department).
- **Outdated References Clarified:** Mentions of "Celery SLA engine" and "Celery tasks" in Rationale #2 and the Evolutionary Path above reflect pre-ADR 0003 framing; per [ADR 0003](0003-asynchronous-task-processing-and-sla-engine.md), SLA evaluation runs synchronously on query without Celery.
- **Future React Evolution:** A future `frontend-react/` SPA consuming the same `/api/v1/*` OpenAPI contracts remains an optional next-phase evolution requiring no backend refactoring.
