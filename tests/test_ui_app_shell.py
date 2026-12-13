"""Tests for Streamlit app shell, auth, KPIs, and Customer Portal integration (Steps 7.2 & 7.3.4)."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.api_client import SupportAPIClient
from src.ui.components.kpi_header import extract_kpi_metrics
from src.ui.components.sidebar import format_health_summary, get_navigation_tabs
from src.ui.state import ROLE_AGENT, ROLE_SUPERVISOR

APP_PATH = str(ROOT / "src" / "ui" / "app.py")


class TestUIAppShellHelpers(unittest.TestCase):
    def test_extract_kpi_metrics_populated_and_empty_no_sentiment(self):
        populated = extract_kpi_metrics(
            {
                "total_tickets": 42,
                "open_tickets": 15,
                "high_critical_open": 6,
                "live_sla_counts": {
                    "ON_TRACK": 9,
                    "APPROACHING_DEADLINE": 4,
                    "BREACHED": 2,
                },
                "mttr_hours": 3.456,
            }
        )
        self.assertEqual(populated["total_tickets"], 42)
        self.assertEqual(populated["open_tickets"], 15)
        self.assertEqual(populated["high_critical_open"], 6)
        self.assertEqual(populated["on_track_sla"], 9)
        self.assertEqual(populated["approaching_sla"], 4)
        self.assertEqual(populated["breached_sla"], 2)
        self.assertEqual(populated["mttr_display"], "3.46 hrs")
        self.assertFalse(populated["is_empty"])
        self.assertFalse(any("sentiment" in k.lower() for k in populated.keys()))

        empty = extract_kpi_metrics(
            {
                "total_tickets": 0,
                "open_tickets": 0,
                "high_critical_open": 0,
                "live_sla_counts": {"ON_TRACK": 0, "APPROACHING_DEADLINE": 0, "BREACHED": 0},
                "mttr_hours": None,
            }
        )
        self.assertTrue(empty["is_empty"])
        self.assertEqual(empty["mttr_display"], "N/A")

        with self.assertRaises(ValueError):
            extract_kpi_metrics(["invalid"])  # type: ignore[arg-type]

    def test_format_health_summary_states(self):
        ok = format_health_summary(
            {
                "status": "ok",
                "api_version": "1.0.0",
                "environment": "development",
                "database_connected": True,
                "models_loaded": True,
            }
        )
        self.assertEqual(ok["tone"], "success")
        self.assertIn("API Online v1.0.0", ok["headline"])

        degraded = format_health_summary(
            {
                "status": "degraded",
                "api_version": "1.0.0",
                "environment": "development",
                "database_connected": False,
                "models_loaded": True,
            }
        )
        self.assertEqual(degraded["tone"], "warning")
        self.assertIn("Database: disconnected", degraded["detail"])

        offline = format_health_summary(None, error_message="Connection refused")
        self.assertEqual(offline["tone"], "error")
        self.assertIn("Connection refused", offline["detail"])

    def test_role_based_navigation_tabs(self):
        public_tabs = get_navigation_tabs(authenticated=False, supervisor=False)
        self.assertEqual([t["id"] for t in public_tabs], ["customer_intake", "customer_status"])

        agent_tabs = get_navigation_tabs(authenticated=True, supervisor=False)
        self.assertEqual(
            [t["id"] for t in agent_tabs],
            ["submit_ticket", "agent_workbench", "model_benchmarks", "operational_analytics"],
        )
        self.assertIn("Agent queue controls", agent_tabs[1]["description"])

        sup_tabs = get_navigation_tabs(authenticated=True, supervisor=True)
        self.assertIn("Supervisor queue controls", sup_tabs[1]["description"])


class TestStreamlitAppShellEndToEnd(unittest.TestCase):
    def _build_mock_client_factory(self, state_box: dict):
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            state_box["calls"].append((request.method, path))
            if path == "/health":
                return httpx.Response(
                    200,
                    json={
                        "status": "ok",
                        "app_name": "Customer Support Intelligence Platform",
                        "api_version": "1.0.0",
                        "environment": "test",
                        "database_connected": True,
                        "models_loaded": True,
                    },
                )
            if path == "/api/v1/analytics/summary":
                key = request.headers.get("X-API-Key")
                if key not in {"agent-valid-1111", "sup-valid-2222"}:
                    return httpx.Response(401, json={"detail": "Invalid API key."})
                if state_box.get("fail_analytics_500"):
                    return httpx.Response(500, json={"detail": "Analytics backend failure."})
                if state_box.get("empty_analytics"):
                    return httpx.Response(
                        200,
                        json={
                            "total_tickets": 0,
                            "open_tickets": 0,
                            "high_critical_open": 0,
                            "live_sla_counts": {
                                "ON_TRACK": 0,
                                "APPROACHING_DEADLINE": 0,
                                "BREACHED": 0,
                            },
                            "by_status": {},
                            "by_priority": {},
                            "by_department": {},
                            "by_category": {},
                            "mttr_hours": None,
                            "mttr_by_category": {},
                            "mttr_by_department": {},
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "total_tickets": 24,
                        "open_tickets": 9,
                        "high_critical_open": 4,
                        "live_sla_counts": {
                            "ON_TRACK": 18,
                            "APPROACHING_DEADLINE": 4,
                            "BREACHED": 2,
                        },
                        "by_status": {"OPEN": 5, "IN_PROGRESS": 4, "RESOLVED": 15},
                        "by_priority": {"CRITICAL": 2, "HIGH": 6, "MEDIUM": 10, "LOW": 6},
                        "by_department": {"PAYMENTS": 10, "LOGISTICS": 14},
                        "by_category": {"PAYMENT": 10, "DELIVERY": 14},
                        "mttr_hours": 4.25,
                        "mttr_by_category": {"PAYMENT": 3.5, "DELIVERY": 5.0},
                        "mttr_by_department": {"PAYMENTS": 3.5, "LOGISTICS": 5.0},
                    },
                )
            if path == "/api/v1/ml/benchmarks" and request.method == "GET":
                key = request.headers.get("X-API-Key")
                if key not in {"agent-valid-1111", "sup-valid-2222"}:
                    return httpx.Response(401, json={"detail": "Invalid API key."})
                cat_best = {
                    "id": 1,
                    "task_name": "category",
                    "model_name": "LogisticRegression",
                    "accuracy": 0.99,
                    "precision_macro": 0.99,
                    "recall_macro": 0.99,
                    "f1_macro": 0.99,
                    "confusion_matrix": {"labels": ["PAYMENT", "DELIVERY"], "matrix": [[10, 0], [0, 14]]},
                    "is_best_model": True,
                    "trained_at": "2026-11-30T14:24:00+00:00",
                }
                prio_best = {
                    "id": 2,
                    "task_name": "priority",
                    "model_name": "LogisticRegression",
                    "accuracy": 0.96,
                    "precision_macro": 0.96,
                    "recall_macro": 0.955,
                    "f1_macro": 0.957,
                    "confusion_matrix": {
                        "labels": ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                        "matrix": [[2, 0, 0, 0], [0, 6, 0, 0], [0, 0, 9, 1], [0, 0, 0, 6]],
                    },
                    "is_best_model": True,
                    "trained_at": "2026-11-30T14:24:00+00:00",
                }
                return httpx.Response(
                    200,
                    json={
                        "category_models": [cat_best],
                        "priority_models": [prio_best],
                        "best_models": {"category": cat_best, "priority": prio_best},
                    },
                )
            if path == "/api/v1/tickets" and request.method == "GET":
                key = request.headers.get("X-API-Key")
                if key not in {"agent-valid-1111", "sup-valid-2222"}:
                    return httpx.Response(401, json={"detail": "Invalid API key."})
                return httpx.Response(
                    200,
                    json={"total": 0, "limit": 25, "offset": 0, "items": []},
                )
            if path == "/api/v1/tickets/CS-10001" and request.method == "GET":
                key = request.headers.get("X-API-Key")
                if key not in {"agent-valid-1111", "sup-valid-2222"}:
                    return httpx.Response(401, json={"detail": "Invalid API key."})
                return httpx.Response(
                    200,
                    json={
                        "id": 1,
                        "ticket_number": "CS-10001",
                        "customer_id": 1,
                        "customer": {"id": 1, "name": "Priya", "email": "priya@example.com", "phone": None},
                        "subject": "Sample shell ticket",
                        "description": "Shell mock detail",
                        "channel": "WEB",
                        "predicted_category": "PAYMENT",
                        "predicted_priority": "HIGH",
                        "priority": "HIGH",
                        "priority_override": None,
                        "department": "PAYMENTS",
                        "category_confidence": 0.90,
                        "priority_confidence": 0.88,
                        "requires_human_review": False,
                        "status": "OPEN",
                        "assigned_to": None,
                        "sla_status": "ON_TRACK",
                        "response_sla_status": "ON_TRACK",
                        "response_sla_breached": False,
                        "response_elapsed_ratio": 0.1,
                        "response_remaining_minutes": 200.0,
                        "response_sla_frozen": False,
                        "resolution_sla_status": "ON_TRACK",
                        "resolution_sla_breached": False,
                        "resolution_elapsed_ratio": 0.1,
                        "resolution_remaining_minutes": 600.0,
                        "resolution_sla_frozen": False,
                        "sla_response_deadline": "2099-12-09T06:00:00+00:00",
                        "sla_resolution_deadline": "2099-12-09T14:00:00+00:00",
                        "created_at": "2026-12-09T02:00:00+00:00",
                        "updated_at": "2026-12-09T02:00:00+00:00",
                        "messages": [],
                        "events": [],
                    },
                )
            return httpx.Response(404, json={"detail": "Not found"})

        transport = httpx.MockTransport(handler)

        def _factory(base_url=None):
            return SupportAPIClient(base_url=base_url or "http://127.0.0.1:8000", transport=transport)

        return _factory

    @staticmethod
    def _all_rendered_text(at: AppTest) -> str:
        chunks: list[str] = []
        for group in (
            at.title,
            at.header,
            at.subheader,
            at.markdown,
            at.caption,
            at.info,
            at.success,
            at.warning,
            at.error,
        ):
            chunks.extend(str(elem.value) for elem in group)
        return "\n".join(chunks)

    def test_public_shell_invalid_signin_agent_kpis_supervisor_and_signout(self):
        state_box = {"calls": [], "empty_analytics": False, "fail_analytics_500": False}
        factory = self._build_mock_client_factory(state_box)

        with patch("src.ui.components.sidebar.get_api_client", side_effect=factory):
            at = AppTest.from_file(APP_PATH)
            at.run()

            # 1. Unauthenticated initial render: public portal only, zero KPI metrics
            self.assertEqual(len(at.exception), 0)
            self.assertFalse(at.session_state["ui_is_authenticated"])
            self.assertEqual(len(at.metric), 0)
            rendered = self._all_rendered_text(at)
            self.assertIn("Customer Support Intelligence Platform", rendered)
            self.assertIn("Customer Portal", rendered)
            self.assertIn("API Online v1.0.0", rendered)
            self.assertNotIn("/api/v1/analytics/summary", [p for _, p in state_box["calls"]])

            # 2. Failed sign-in (401): rejects auth, keeps key unstored and unexposed
            at.sidebar.selectbox[0].set_value(ROLE_AGENT)
            at.sidebar.text_input[2].input("bad-secret-key-0000")
            at.sidebar.button[0].click().run()

            self.assertFalse(at.session_state["ui_is_authenticated"])
            self.assertEqual(at.session_state["ui_api_key"], "")
            self.assertEqual(len(at.metric), 0)
            rendered_after_fail = self._all_rendered_text(at)
            self.assertIn("401", rendered_after_fail)
            self.assertNotIn("bad-secret-key-0000", rendered_after_fail)

            # 3. Valid Agent sign-in: validates via backend and renders live 6 KPI cards
            at.sidebar.selectbox[0].set_value(ROLE_AGENT)
            at.sidebar.text_input[1].input("Priya Sharma")
            at.sidebar.text_input[2].input("agent-valid-1111")
            at.sidebar.button[0].click().run()

            self.assertEqual(len(at.exception), 0)
            self.assertTrue(at.session_state["ui_is_authenticated"])
            self.assertEqual(at.session_state["ui_role"], ROLE_AGENT)
            self.assertEqual(at.session_state["ui_staff_name"], "Priya Sharma")
            self.assertEqual(len(at.metric), 6)
            metric_map = {m.label: m.value for m in at.metric}
            self.assertEqual(
                metric_map,
                {
                    "Total Tickets": "24",
                    "Open Tickets": "9",
                    "High / Critical Open": "4",
                    "Approaching SLA": "4",
                    "Breached SLA": "2",
                    "Avg MTTR": "4.25 hrs",
                },
            )
            rendered_agent = self._all_rendered_text(at)
            self.assertIn("Support Agent View", rendered_agent)
            self.assertNotIn("agent-valid-1111", rendered_agent)
            self.assertEqual(len([p for _, p in state_box["calls"] if p == "/api/v1/ml/benchmarks"]), 1)
            self.assertGreaterEqual(len(at.get("plotly_chart")), 10)

            # 4. Empty dataset handling (no fake numbers) — benchmark cache prevents redundant benchmark call
            state_box["empty_analytics"] = True
            at.run()
            empty_metrics = {m.label: m.value for m in at.metric}
            self.assertEqual(empty_metrics["Total Tickets"], "0")
            self.assertEqual(empty_metrics["Avg MTTR"], "N/A")
            self.assertIn("live empty database (0 tickets)", self._all_rendered_text(at))
            self.assertEqual(len([p for _, p in state_box["calls"] if p == "/api/v1/ml/benchmarks"]), 1)

            # 5. Analytics API 500 error shows alert without fake KPI cards
            state_box["empty_analytics"] = False
            state_box["fail_analytics_500"] = True
            at.run()
            self.assertEqual(len(at.metric), 0)
            self.assertIn("Analytics backend failure.", self._all_rendered_text(at))

            # 6. Sign Out clears sensitive state, restores Customer Portal, and allows Supervisor sign-in
            state_box["fail_analytics_500"] = False
            at.session_state["ui_selected_ticket"] = "CS-10001"
            at.session_state["ui_llm_drafts"] = {"CS-10001": "Sensitive reply draft"}
            at.sidebar.button[0].click().run()

            self.assertFalse(at.session_state["ui_is_authenticated"])
            self.assertEqual(at.session_state["ui_api_key"], "")
            self.assertIsNone(at.session_state["ui_selected_ticket"])
            self.assertEqual(at.session_state["ui_llm_drafts"], {})
            self.assertNotIn("_benchmarks_payload_cache", at.session_state)
            self.assertEqual(len(at.metric), 0)

            at.sidebar.selectbox[0].set_value(ROLE_SUPERVISOR)
            at.sidebar.text_input[1].input("Vikram Malhotra")
            at.sidebar.text_input[2].input("sup-valid-2222")
            at.sidebar.button[0].click().run()

            self.assertTrue(at.session_state["ui_is_authenticated"])
            self.assertEqual(at.session_state["ui_role"], ROLE_SUPERVISOR)
            rendered_sup = self._all_rendered_text(at)
            self.assertIn("**Supervisor View**", rendered_sup)
            self.assertIn("Ticket Queue", rendered_sup)
            self.assertIn("ML Model Benchmarks", rendered_sup)
            self.assertIn("Operational Analytics", rendered_sup)
            self.assertNotIn("sup-valid-2222", rendered_sup)
            self.assertEqual(len([p for _, p in state_box["calls"] if p == "/api/v1/ml/benchmarks"]), 2)

    def test_sidebar_offline_health_and_invalid_url_error(self):
        def offline_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        transport = httpx.MockTransport(offline_handler)

        def offline_factory(base_url=None):
            return SupportAPIClient(
                base_url=base_url or "http://127.0.0.1:8000",
                transport=transport,
            )

        with patch("src.ui.components.sidebar.get_api_client", side_effect=offline_factory):
            at = AppTest.from_file(APP_PATH)
            at.run()
            self.assertEqual(len(at.exception), 0)
            rendered = self._all_rendered_text(at)
            self.assertIn("Backend Unreachable", rendered)

            at.sidebar.text_input[0].input("ftp://invalid-host").run()
            self.assertIn("API_BASE_URL must use http:// or https://", self._all_rendered_text(at))


class TestCustomerPortalAppIntegration(unittest.TestCase):
    @staticmethod
    def _all_rendered_text(at: AppTest) -> str:
        chunks: list[str] = []
        for group in (
            at.title,
            at.header,
            at.subheader,
            at.markdown,
            at.caption,
            at.info,
            at.success,
            at.warning,
            at.error,
        ):
            chunks.extend(str(elem.value) for elem in group)
        return "\n".join(chunks)

    def _build_portal_and_staff_factory(self, state_box: dict):
        def handler(request: httpx.Request) -> httpx.Response:
            body_text = request.content.decode("utf-8") if request.content else ""
            headers_lower = {k.lower(): v for k, v in request.headers.items()}
            state_box["calls"].append(
                {
                    "method": request.method,
                    "path": request.url.path,
                    "headers": headers_lower,
                    "json": json.loads(body_text) if body_text else None,
                }
            )
            path = request.url.path
            if path == "/health":
                return httpx.Response(
                    200,
                    json={
                        "status": "ok",
                        "app_name": "Customer Support Intelligence Platform",
                        "api_version": "1.0.0",
                        "environment": "test",
                        "database_connected": True,
                        "models_loaded": True,
                    },
                )
            if path == "/api/v1/analytics/summary":
                if headers_lower.get("x-api-key") not in {"agent-valid-1111", "sup-valid-2222"}:
                    return httpx.Response(401, json={"detail": "Invalid API key."})
                return httpx.Response(
                    200,
                    json={
                        "total_tickets": 10,
                        "open_tickets": 4,
                        "high_critical_open": 2,
                        "live_sla_counts": {
                            "ON_TRACK": 8,
                            "APPROACHING_DEADLINE": 1,
                            "BREACHED": 1,
                        },
                        "mttr_hours": 2.5,
                    },
                )
            if path == "/api/v1/ml/benchmarks" and request.method == "GET":
                key = request.headers.get("X-API-Key")
                if key not in {"agent-valid-1111", "sup-valid-2222"}:
                    return httpx.Response(401, json={"detail": "Invalid API key."})
                cat_best = {
                    "id": 1,
                    "task_name": "category",
                    "model_name": "LogisticRegression",
                    "accuracy": 0.99,
                    "precision_macro": 0.99,
                    "recall_macro": 0.99,
                    "f1_macro": 0.99,
                    "confusion_matrix": {"labels": ["PAYMENT", "DELIVERY"], "matrix": [[10, 0], [0, 14]]},
                    "is_best_model": True,
                    "trained_at": "2026-11-30T14:24:00+00:00",
                }
                prio_best = {
                    "id": 2,
                    "task_name": "priority",
                    "model_name": "LogisticRegression",
                    "accuracy": 0.96,
                    "precision_macro": 0.96,
                    "recall_macro": 0.955,
                    "f1_macro": 0.957,
                    "confusion_matrix": {
                        "labels": ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                        "matrix": [[2, 0, 0, 0], [0, 6, 0, 0], [0, 0, 9, 1], [0, 0, 0, 6]],
                    },
                    "is_best_model": True,
                    "trained_at": "2026-11-30T14:24:00+00:00",
                }
                return httpx.Response(
                    200,
                    json={
                        "category_models": [cat_best],
                        "priority_models": [prio_best],
                        "best_models": {"category": cat_best, "priority": prio_best},
                    },
                )
            if path == "/api/v1/tickets" and request.method == "GET":
                if headers_lower.get("x-api-key") not in {"agent-valid-1111", "sup-valid-2222"}:
                    return httpx.Response(401, json={"detail": "Invalid API key."})
                return httpx.Response(
                    200,
                    json={"total": 0, "limit": 25, "offset": 0, "items": []},
                )
            if path == "/api/v1/tickets" and request.method == "POST":
                return httpx.Response(
                    201,
                    json={
                        "id": 101,
                        "ticket_number": "CS-10101",
                        "customer_id": 1,
                        "customer": {
                            "id": 1,
                            "name": "Alice",
                            "email": "alice@example.com",
                            "phone": None,
                        },
                        "subject": "App Portal Ticket",
                        "description": "Order delay test",
                        "channel": "WEB",
                        "predicted_category": "DELIVERY",
                        "predicted_priority": "HIGH",
                        "priority": "HIGH",
                        "department": "LOGISTICS",
                        "category_confidence": 0.91,
                        "priority_confidence": 0.87,
                        "requires_human_review": False,
                        "inference_latency_ms": 9.1,
                        "status": "OPEN",
                        "assigned_to": "HiddenAgent",
                        "sla_status": "ON_TRACK",
                        "sla_response_deadline": "2099-12-09T06:00:00+00:00",
                        "sla_resolution_deadline": "2099-12-09T14:00:00+00:00",
                        "llm_summary": "Internal summary",
                        "suggested_response": "Internal draft",
                        "created_at": "2026-12-09T02:00:00+00:00",
                    },
                )
            if path == "/api/v1/tickets/status" and request.method == "POST":
                return httpx.Response(
                    200,
                    json={
                        "ticket_number": "CS-10101",
                        "subject": "App Portal Ticket",
                        "channel": "WEB",
                        "status": "IN_PROGRESS",
                        "priority": "HIGH",
                        "department": "LOGISTICS",
                        "sla_status": "APPROACHING_DEADLINE",
                        "sla_response_deadline": "2099-12-09T06:00:00+00:00",
                        "sla_resolution_deadline": "2099-12-09T14:00:00+00:00",
                        "first_responded_at": "2026-12-09T02:30:00+00:00",
                        "resolved_at": None,
                    },
                )
            return httpx.Response(404, json={"detail": "Not found"})

        transport = httpx.MockTransport(handler)

        def _factory(base_url=None):
            return SupportAPIClient(
                base_url=base_url or "http://127.0.0.1:8000",
                transport=transport,
            )

        return _factory

    def test_public_portal_navigation_state_preservation_and_staff_key_isolation(self):
        state_box = {"calls": []}
        factory = self._build_portal_and_staff_factory(state_box)

        with patch("src.ui.components.sidebar.get_api_client", side_effect=factory):
            at = AppTest.from_file(APP_PATH)
            at.run()

            # 1. Public view exposes Submit Ticket & Track Ticket Status without staff auth
            self.assertEqual(len(at.exception), 0)
            self.assertFalse(at.session_state["ui_is_authenticated"])
            self.assertEqual(len(at.tabs), 2)
            self.assertEqual(len(at.metric), 0)

            # 2. Track Ticket Status on Tab 1 first -> sends POST /api/v1/tickets/status without X-API-Key
            at.tabs[1].text_input[0].input("CS-10101")
            at.tabs[1].text_input[1].input("alice@example.com")
            at.tabs[1].button[0].click().run()

            status_calls = [c for c in state_box["calls"] if c["path"] == "/api/v1/tickets/status"]
            self.assertEqual(len(status_calls), 1)
            self.assertNotIn("x-api-key", status_calls[0]["headers"])
            self.assertIsNotNone(at.session_state["ui_last_customer_status"])

            # 3. Submit Ticket on Tab 0 -> sends POST /api/v1/tickets without X-API-Key
            #    AND preserves Track Ticket Status inputs + result on Tab 1 across st.rerun()
            at.tabs[0].text_input[0].input("Alice")
            at.tabs[0].text_input[1].input("alice@example.com")
            at.tabs[0].text_input[3].input("App Portal Ticket")
            at.tabs[0].text_area[0].input("Order delay test")
            at.tabs[0].button[0].click().run()

            self.assertEqual(len(at.exception), 0)
            post_calls = [c for c in state_box["calls"] if c["path"] == "/api/v1/tickets"]
            self.assertEqual(len(post_calls), 1)
            self.assertNotIn("x-api-key", post_calls[0]["headers"])
            self.assertNotIn("priority_override", post_calls[0]["json"])
            self.assertIsNotNone(at.session_state["ui_last_created_ticket"])
            self.assertIsNotNone(at.session_state["ui_last_customer_status"])
            self.assertEqual(at.tabs[1].text_input[0].value, "CS-10101")
            self.assertEqual(at.tabs[1].text_input[1].value, "alice@example.com")
            rendered_public = self._all_rendered_text(at)
            self.assertIn("CS-10101", rendered_public)
            self.assertIn("Approaching SLA", rendered_public)
            self.assertNotIn("HiddenAgent", rendered_public)
            self.assertNotIn("0.91", rendered_public)

            # 4. Staff Agent sign-in preserves 6 KPIs + 4 tabs AND portal never leaks X-API-Key
            at.sidebar.selectbox[0].set_value(ROLE_AGENT)
            at.sidebar.text_input[2].input("agent-valid-1111")
            at.sidebar.button[0].click().run()

            self.assertTrue(at.session_state["ui_is_authenticated"])
            self.assertGreaterEqual(len(at.metric), 6)
            metric_map = {m.label: m.value for m in at.metric}
            self.assertEqual(metric_map["Total Tickets"], "10")
            self.assertEqual(metric_map["Approaching SLA"], "1")

            # Authenticated staff submits customer status lookup -> MUST NOT attach staff X-API-Key
            at.tabs[0].tabs[1].text_input[0].input("CS-10101")
            at.tabs[0].tabs[1].text_input[1].input("alice@example.com")
            at.tabs[0].tabs[1].button[0].click().run()

            status_calls_after_login = [
                c for c in state_box["calls"] if c["path"] == "/api/v1/tickets/status"
            ]
            self.assertEqual(len(status_calls_after_login), 2)
            self.assertNotIn("x-api-key", status_calls_after_login[1]["headers"])

            # 5. Sign Out cleans up auth + portal session data and hides staff tabs/KPIs
            at.sidebar.button[0].click().run()
            self.assertFalse(at.session_state["ui_is_authenticated"])
            self.assertEqual(at.session_state["ui_api_key"], "")
            self.assertIsNone(at.session_state["ui_last_customer_status"])
            self.assertIsNone(at.session_state["ui_last_created_ticket"])
            self.assertEqual(len(at.metric), 0)
            self.assertEqual(len(at.tabs), 2)

    def test_app_shell_workbench_e2e_rbac_errors_refresh_and_signout(self):
        """Step 7.4.5 E2E: App Shell (app.py) -> KPI Header + Customer Portal + Workbench -> Real FastAPI."""
        from datetime import datetime, timedelta, timezone
        import tempfile
        from fastapi.testclient import TestClient
        from sqlalchemy.orm import Session, sessionmaker

        from src.api.dependencies import get_prediction_service_dep
        from src.api.main import create_app
        from src.core.config import Settings
        from src.database.seed import seed_model_evaluations
        from src.database.session import Base, create_db_engine, get_db
        from src.services.routing_service import route_ticket
        from src.services.ticket_service import TicketService

        class _StubPred:
            def __init__(self):
                self._is_loaded = True

            def load_models(self):
                self._is_loaded = True

            def predict_and_route(
                self,
                subject=None,
                description=None,
                text=None,
                priority_override=None,
                created_at=None,
            ):
                routed = route_ticket(
                    category="PAYMENT",
                    predicted_priority="LOW",
                    category_confidence=0.92,
                    priority_confidence=0.90,
                    priority_override=priority_override,
                    created_at=created_at,
                )
                return {
                    "predicted_category": "PAYMENT",
                    "predicted_priority": "LOW",
                    "category_confidence": 0.92,
                    "priority_confidence": 0.90,
                    "confidence_threshold": 0.65,
                    "latency_ms": 1.0,
                    **routed,
                }

        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        db_path = Path(tmp_dir.name) / "app_shell_e2e.db"
        engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(bind=engine)
        TestSession = sessionmaker(
            bind=engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )

        agent_key = "shell-agent-key-1111"
        sup_key = "shell-sup-key-2222"
        stub_pred = _StubPred()
        app_settings = Settings(
            _env_file=None,
            DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
            AGENT_API_KEY=agent_key,
            SUPERVISOR_API_KEY=sup_key,
            OPENAI_API_KEY=None,
        )
        fastapi_app = create_app(app_settings=app_settings)

        def _override_get_db():
            db = TestSession()
            try:
                yield db
                db.commit()
            except Exception:
                db.rollback()
                raise
            finally:
                db.close()

        fastapi_app.dependency_overrides[get_db] = _override_get_db
        fastapi_app.dependency_overrides[get_prediction_service_dep] = lambda: stub_pred

        with TestSession() as seed_db:
            svc = TicketService(prediction_service=stub_pred)
            created = svc.create_ticket(
                seed_db,
                customer_name="Rohan Das",
                customer_email="rohan@example.com",
                subject="Gateway settlement hold",
                description="Payment deducted twice for invoice INV-505",
                channel="WEB",
                created_at=datetime.now(timezone.utc) - timedelta(hours=2),
                commit=True,
            )
            ticket_num = created["ticket_number"]
            seed_model_evaluations(seed_db)
            seed_db.commit()

        with patch("src.api.main.get_prediction_service", return_value=stub_pred), patch(
            "src.api.main.check_db_connection", return_value=True
        ), patch(
            "src.api.routes.health.check_db_connection", return_value=True
        ):
            api_client = TestClient(fastapi_app)
            self.addCleanup(api_client.close)

            faults: dict = {"tickets_connect_error": False, "override_empty_tickets": False}
            recorded: list[dict] = []

            def _handler(request: httpx.Request) -> httpx.Response:
                path = request.url.path
                headers_lower = {k.lower(): v for k, v in request.headers.items()}
                recorded.append(
                    {
                        "method": request.method,
                        "path": path,
                        "headers": headers_lower,
                    }
                )
                if path == "/api/v1/tickets" and request.method == "GET":
                    if faults["tickets_connect_error"]:
                        raise httpx.ConnectError("tickets service offline", request=request)
                    if faults["override_empty_tickets"]:
                        return httpx.Response(200, json={"total": 0, "limit": 25, "offset": 0, "items": []})

                resp = api_client.request(
                    method=request.method,
                    url=str(request.url.raw_path.decode("ascii")),
                    headers=dict(request.headers),
                    content=request.content,
                )
                return httpx.Response(
                    status_code=resp.status_code,
                    headers=dict(resp.headers),
                    content=resp.content,
                )

            transport = httpx.MockTransport(_handler)

            def _factory(base_url=None):
                return SupportAPIClient(
                    base_url=base_url or "http://127.0.0.1:8000",
                    transport=transport,
                )

            def _ti(app_inst: AppTest, prefix: str):
                return next(t for t in app_inst.text_input if t.label.startswith(prefix))

            def _ta(app_inst: AppTest, prefix: str):
                return next(t for t in app_inst.text_area if t.label.startswith(prefix))

            def _cb(app_inst: AppTest, prefix: str):
                return next(c for c in app_inst.checkbox if c.label.startswith(prefix))

            with patch("src.ui.components.sidebar.get_api_client", side_effect=_factory):
                at = AppTest.from_file(APP_PATH, default_timeout=10)
                at.session_state["ui_api_base_url"] = "https://support.example.com"
                at.run()

                # 1. Unauthenticated: 0 staff endpoints called, 2 public tabs only
                self.assertFalse(at.session_state["ui_is_authenticated"])
                self.assertEqual(len(at.tabs), 2)
                self.assertFalse(
                    any(
                        c["path"].startswith("/api/v1/tickets")
                        or c["path"] == "/api/v1/analytics/summary"
                        or c["path"] == "/api/v1/ml/benchmarks"
                        for c in recorded
                    )
                )

                # 2. Agent sign-in -> KPIs + empty & network failure resilience (no crash)
                at.sidebar.selectbox[0].set_value(ROLE_AGENT)
                at.sidebar.text_input[2].input(agent_key)
                at.sidebar.button[0].click().run()
                self.assertTrue(at.session_state["ui_is_authenticated"])
                tab_labels = [t.label for t in at.tabs]
                for expected_tab in (
                    "Submit Ticket",
                    "Agent Workbench",
                    "Model Benchmarks",
                    "Operational Analytics",
                ):
                    self.assertIn(expected_tab, tab_labels)
                kpi_map = {m.label: m.value for m in at.metric}
                self.assertEqual(kpi_map["Total Tickets"], "1")
                self.assertEqual(kpi_map["Open Tickets"], "1")
                self.assertEqual(kpi_map["Avg MTTR"], "N/A")

                # Agent view MUST NOT render Supervisor Assign/Override controls
                self.assertFalse(any(b.label in {"Assign Ticket", "Apply Priority Override"} for b in at.button))

                # Empty queue renders clear empty message without crashing
                faults["override_empty_tickets"] = True
                at.run()
                self.assertIn("No tickets match the current queue filters.", self._all_rendered_text(at))
                faults["override_empty_tickets"] = False

                # Network failure on /tickets shows clear error without crashing app shell
                faults["tickets_connect_error"] = True
                at.run()
                self.assertEqual(len(at.exception), 0)
                self.assertIn("Backend connection error while trying to load ticket queue", self._all_rendered_text(at))
                faults["tickets_connect_error"] = False

                # 3. Single-pass queue + inspect + HITL summary + Reply (verify zero duplicate calls per rerun)
                calls_before_inspect = len(recorded)
                at.run()
                cycle_calls = recorded[calls_before_inspect:]
                self.assertEqual(len([c for c in cycle_calls if c["path"] == "/api/v1/analytics/summary"]), 1)
                self.assertEqual(len([c for c in cycle_calls if c["path"] == "/api/v1/ml/benchmarks"]), 0)
                self.assertEqual(len([c for c in cycle_calls if c["path"] == "/api/v1/tickets"]), 1)

                # Agent has Model Benchmarks & Operational Analytics rendered cleanly (no sentiment, no /ml/predict)
                rendered_phase75 = self._all_rendered_text(at)
                self.assertIn("Selected Best Category Model: **LogisticRegression**", rendered_phase75)
                self.assertIn("python -m src.ml.train", rendered_phase75)
                self.assertIn("Tickets by Category", json.dumps([c.proto.spec for c in at.get("plotly_chart")]))
                self.assertNotIn("sentiment", rendered_phase75.lower())
                self.assertFalse(any(c["path"] == "/api/v1/ml/predict" for c in recorded))

                next(b for b in at.button if b.label == "Inspect").click().run()
                self.assertEqual(at.session_state["ui_selected_ticket"], ticket_num)
                self.assertIn("Gateway settlement hold", self._all_rendered_text(at))

                next(b for b in at.button if b.label == "Generate AI Summary").click().run()
                _cb(at, "I have reviewed and approved this reply").check().run()
                next(b for b in at.button if b.label == "Send Approved Reply").click().run()
                self.assertEqual(len([c for c in recorded if c["path"].endswith("/reply")]), 1)
                self.assertIn("Status: **IN_PROGRESS**", self._all_rendered_text(at))

                # 4. Spoofed Supervisor UI role using AGENT_API_KEY gets authoritative 403 & keeps input
                at.session_state["ui_role"] = ROLE_SUPERVISOR
                at.run()
                _ti(at, "Assign To Agent").input("Agent_Spoof_Test")
                _cb(at, "I confirm assigning").check().run()
                next(b for b in at.button if b.label == "Assign Ticket").click().run()
                self.assertIn("Access denied (403)", self._all_rendered_text(at))
                self.assertEqual(_ti(at, "Assign To Agent").value, "Agent_Spoof_Test")

                # 5. Real Supervisor key assigns, resolves, and refreshes KPI header (Open 1->0, MTTR numeric)
                at.session_state["ui_api_key"] = sup_key
                at.run()
                _ti(at, "Assign To Agent").input("Agent_Priya")
                _cb(at, "I confirm assigning").check().run()
                next(b for b in at.button if b.label == "Assign Ticket").click().run()
                self.assertIn("Assignee: **Agent_Priya**", self._all_rendered_text(at))

                _ta(at, "Resolution Note").input("Refund processed cleanly")
                _cb(at, "I confirm this ticket is resolved").check().run()
                next(b for b in at.button if b.label == "Resolve Ticket").click().run()
                updated_kpis = {m.label: m.value for m in at.metric}
                self.assertEqual(updated_kpis["Open Tickets"], "0")
                self.assertNotEqual(updated_kpis["Avg MTTR"], "N/A")
                self.assertIn("Status: **RESOLVED**", self._all_rendered_text(at))

                # Supervisor Refresh Benchmarks & Refresh Analytics trigger fresh REST calls + MTTR charts render
                benchmarks_calls_before = len([c for c in recorded if c["path"] == "/api/v1/ml/benchmarks"])
                next(b for b in at.button if b.label == "Refresh Benchmarks").click().run()
                self.assertEqual(
                    len([c for c in recorded if c["path"] == "/api/v1/ml/benchmarks"]),
                    benchmarks_calls_before + 1,
                )

                analytics_calls_before = len([c for c in recorded if c["path"] == "/api/v1/analytics/summary"])
                next(b for b in at.button if b.label == "Refresh Analytics").click().run()
                # KPI header runs once + Refresh Analytics inside operational_analytics runs once
                self.assertEqual(
                    len([c for c in recorded if c["path"] == "/api/v1/analytics/summary"]),
                    analytics_calls_before + 2,
                )
                all_specs = json.dumps([c.proto.spec for c in at.get("plotly_chart")])
                self.assertIn("Mean Time to Resolution (MTTR) by Category", all_specs)
                self.assertIn("Mean Time to Resolution (MTTR) by Department", all_specs)

                # 6. Authenticated Customer Portal status lookup never attaches staff X-API-Key
                at.tabs[0].tabs[1].text_input[0].input(ticket_num)
                at.tabs[0].tabs[1].text_input[1].input("rohan@example.com")
                at.tabs[0].tabs[1].button[0].click().run()
                status_calls = [c for c in recorded if c["path"] == "/api/v1/tickets/status"]
                self.assertEqual(len(status_calls), 1)
                self.assertNotIn("x-api-key", status_calls[0]["headers"])
                self.assertIn(ticket_num, self._all_rendered_text(at))

                # 7. Sign Out cleans all auth, drafts, workbench & Phase 7.5 keys while preserving ui_api_base_url
                at.sidebar.button[0].click().run()
                self.assertFalse(at.session_state["ui_is_authenticated"])
                self.assertEqual(at.session_state["ui_api_key"], "")
                self.assertIsNone(at.session_state["ui_selected_ticket"])
                self.assertEqual(at.session_state["ui_llm_drafts"], {})
                self.assertEqual(at.session_state["ui_api_base_url"], "https://support.example.com")
                self.assertEqual(len(at.tabs), 2)
                self.assertEqual(len(at.metric), 0)
                self.assertFalse(
                    any(
                        isinstance(k, str)
                        and k.startswith(
                            (
                                "_workbench_",
                                "workbench_reply_",
                                "workbench_lifecycle_",
                                "_benchmarks_",
                                "benchmarks_",
                                "ui_ml_benchmarks",
                                "_analytics_",
                                "analytics_",
                                "ui_operational_analytics",
                            )
                        )
                        for k in at.session_state._state.filtered_state.keys()
                    )
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
