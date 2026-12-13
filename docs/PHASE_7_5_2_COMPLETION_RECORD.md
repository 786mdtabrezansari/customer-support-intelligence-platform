# Phase 7.5.2 Completion Record — Model Benchmarks Dashboard

**Milestone:** Phase 7 — Step 7.5.2 (Model Benchmarks Dashboard)  
**Status:** Implementation Complete (Step 7.5.2 Only; Full Phase 7.5 Pending Steps 7.5.3 & 7.5.4)  
**Record Date:** 2026-12-10  
**Scope Note:** This document preserves the reported Step 7.5.2 implementation run details. It records Step 7.5.2 completion only and does not claim independent third-party verification or overall Phase 7.5 completion. At the time of this record, Steps **7.5.3** and **7.5.4** had **not been started**.

---

## 1. Implementation Summary

Step 7.5.2 implemented the authenticated Streamlit **Model Benchmarks Dashboard** in `src/ui/components/model_benchmarks.py` along with its AppTest and ADR 0006 isolation test suite in `tests/test_ui_model_benchmarks.py`.

The dashboard compares **Category** and **Priority** classifiers across the four supported models (**LogisticRegression**, **MultinomialNB**, **CalibratedLinearSVC**, **RandomForest**) using only API-exposed macro classification metrics, interactive Plotly visualizations, and labeled confusion matrices, while maintaining strict ADR 0006 UI-to-backend REST isolation.

---

## 2. Exact Files Created and Modified (Step 7.5.2)

- **Created:** `src/ui/components/model_benchmarks.py`
- **Created:** `tests/test_ui_model_benchmarks.py`
- **Modified Application, Test, Backend, Database, or Configuration Files:** None (`src/ui/app.py`, `src/ui/state.py`, `src/ui/components/analytics_logic.py`, backend modules, database/Alembic files, `requirements.txt`, and `README.md` remained untouched during Step 7.5.2).

---

## 3. Functions and Components Created

Located in `src/ui/components/model_benchmarks.py`:

- **`render_model_benchmarks_view(*, client_factory=None)`**
  - Entrypoint component guarded by `is_authenticated()`.
  - Fetches benchmark evaluations exclusively through `SupportAPIClient.get_ml_benchmarks()` (`GET /api/v1/ml/benchmarks`).
  - Manages session-state caching, explicit **Refresh Benchmarks** reloading, offline CLI retraining notice rendering, and sequential Category and Priority sections.
- **`_render_task_benchmark_section(payload, *, task_name, section_title, section_caption)`**
  - Delegates data normalization, DataFrame preparation, grouped bar chart construction, and heatmap generation to `src/ui/components/analytics_logic.py`.
  - Renders per-task (**Category Classification** and **Priority Classification**):
    - Selected best-model banner (`model_name`, `f1_macro`, `accuracy`, `trained_at`).
    - Styled comparison table displaying **only** API-exposed metrics: `accuracy`, `precision_macro`, `recall_macro`, `f1_macro`, best-model indicator (`is_best_model`), and `trained_at` (excluding weighted metrics, `log_loss`, and any sentiment metrics).
    - Grouped Plotly metric comparison bar chart (`st.plotly_chart`).
    - Model selector defaulting to the best available model.
    - Labeled Plotly Confusion Matrix heatmap for the selected model, with clear warnings and safe fallback rendering when confusion matrix data is missing or mismatched.
- **`_render_offline_retraining_notice()`**
  - Displays offline CLI retraining and seeding instructions:
    - Retrain models offline: `python -m src.ml.train`
    - Refresh persisted benchmark results: `python -m src.database.seed`
  - Explicitly distinguishes offline retraining from the **Refresh Benchmarks** button.
- **`_format_benchmarks_error(exc)` & `_format_metric_display(value)`**
  - Maps HTTP `401`, `403`, `429`, `5xx`, and `APIConnectionError` responses to clear UI messages without exposing API keys, credentials, or internal secrets.

---

## 4. API Integration Details

- **Endpoint Consumed:** `GET /api/v1/ml/benchmarks` via `SupportAPIClient.get_ml_benchmarks(api_key=...)`.
- **ADR 0006 Isolation:** Zero direct imports or access to `saved_models/`, `src.database`, `src.services`, `src.ml`, `src.core.config`, `src.schemas`, `sqlalchemy`, or `psycopg2`.
- **Excluded Scope:** No Live ML Triage Preview (`POST /api/v1/ml/predict` is never called), no backend retraining endpoint, and no sentiment analysis or sentiment metrics.

---

## 5. Benchmark Caching and Refresh Behavior

- **Authenticated-Session Caching:** Stores the fetched payload in server-side `st.session_state["_benchmarks_payload_cache"]` scoped by `ui_api_base_url`. Unrelated Streamlit reruns and confusion-matrix model selector changes read from cache and trigger `0` additional API requests.
- **Explicit Refresh:** Clicking **Refresh Benchmarks** bypasses the cache, shows a loading spinner, re-queries `GET /api/v1/ml/benchmarks`, and clears stale cache on failure. The UI explicitly states that refreshing reloads persisted metrics from PostgreSQL and **does not** retrain models.
- **Sign-Out Cleanup Compatibility:** Uses `_benchmarks_*` and `benchmarks_*` state key prefixes cleared by `sign_out_staff()` (implemented in Step 7.5.1 in `src/ui/state.py`).

---

## 6. Authentication and RBAC Verification

- **Unauthenticated Isolation:** Unauthenticated visitors receive a staff-authentication warning (`st.warning`), a disabled refresh control, and trigger **zero** API calls to `/api/v1/ml/benchmarks`.
- **Agent and Supervisor Access:** Both `AGENT` and `SUPERVISOR` roles can render and interact with the Category and Priority benchmark sections.
- **Authoritative Backend RBAC & Error States:** HTTP `401`, `403`, `500`, network connection errors (`httpx.ConnectError`), empty benchmark payloads, and missing/mismatched confusion matrices are handled cleanly without exposing staff API keys.

---

## 7. Testing Commands and Reported Results

*Note: Results below are those reported by the Step 7.5.2 implementation test run (run with the project `.venv` interpreter against `httpx.MockTransport` and clean-subprocess ADR 0006 isolation checks; live PostgreSQL tests were not part of this focused run).*

### Commands Executed

```bash
python -m unittest tests.test_ui_model_benchmarks -v
```

*(Executed in `.venv` as `.\.venv\Scripts\python.exe -m unittest tests.test_ui_model_benchmarks -v`)*

```bash
python -m unittest tests.test_ui_analytics_logic tests.test_ui_api_client tests.test_ui_helpers -v
```

*(Executed in `.venv` as `.\.venv\Scripts\python.exe -m unittest tests.test_ui_analytics_logic tests.test_ui_api_client tests.test_ui_helpers -v`)*

### Reported Test Counts

| Test Suite | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: |
| Step 7.5.2 AppTest & ADR 0006 isolation | 6 | 0 | 0 |
| UI logic, API client & state regression | 23 | 0 | 0 |
| Total | 29 | 0 | 0 |

---

## 8. Confirmations, Deviations, and Remaining Phase 7.5 Work

- **Packages Installed:** None (`requirements.txt` unchanged).
- **Deviations / Unresolved Issues:** None reported.
- **Remaining Phase 7.5 Work (Not Started at Time of This Record):**
  - **Step 7.5.3:** Operational Analytics Dashboard (`src/ui/components/operational_analytics.py` and `tests/test_ui_operational_analytics.py`) — **Not Started**.
  - **Step 7.5.4:** App Shell Integration (`src/ui/app.py`), Documentation (`README.md`), and Final Verification — **Not Started**.
