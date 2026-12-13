"""AppTest and ADR 0006 isolation tests for Operational Analytics Dashboard (Phase 7 Step 7.5.3)."""

import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.api_client import SupportAPIClient
from src.ui.state import ROLE_AGENT, ROLE_SUPERVISOR

_ANALYTICS_STANDALONE_HARNESS = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
from src.ui.components.operational_analytics import render_operational_analytics_view
render_operational_analytics_view()
"""

_ANALYTICS_SUPPLIED_SUMMARY_HARNESS = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
import streamlit as st
from src.ui.components.operational_analytics import render_operational_analytics_view
summary = st.session_state.get("_test_supplied_summary")
render_operational_analytics_view(summary=summary)
"""


def _sample_analytics_summary(*, total: int = 24, mttr_hours: float = 4.25) -> dict:
    return {
        "total_tickets": total,
        "open_tickets": 9,
        "high_critical_open": 4,
        "live_sla_counts": {
            "ON_TRACK": 18,
            "APPROACHING_DEADLINE": 4,
            "BREACHED": 2,
        },
        "by_status": {
            "OPEN": 5,
            "ASSIGNED": 2,
            "IN_PROGRESS": 1,
            "ESCALATED": 1,
            "RESOLVED": 12,
            "CLOSED": 3,
        },
        "by_priority": {
            "LOW": 6,
            "MEDIUM": 10,
            "HIGH": 6,
            "CRITICAL": 2,
        },
        "by_department": {
            "PAYMENTS": 10,
            "LOGISTICS": 8,
            "TECHNICAL": 4,
            "ACCOUNTS": 2,
        },
        "by_category": {
            "PAYMENT": 10,
            "DELIVERY": 8,
            "TECHNICAL": 4,
            "ACCOUNT": 2,
        },
        "mttr_hours": mttr_hours,
        "mttr_by_category": {
            "PAYMENT": 3.5,
            "DELIVERY": 5.0,
            "TECHNICAL": 4.2,
        },
        "mttr_by_department": {
            "PAYMENTS": 3.5,
            "LOGISTICS": 5.0,
            "TECHNICAL": 4.2,
        },
    }


class TestOperationalAnalyticsDashboard(unittest.TestCase):
    @staticmethod
    def _all_rendered_text(at: AppTest) -> str:
        chunks: list[str] = []
        for group in (
            at.header,
            at.subheader,
            at.markdown,
            at.caption,
            at.text,
            at.info,
            at.success,
            at.warning,
            at.error,
        ):
            chunks.extend(str(elem.value) for elem in group)
        return "\n".join(chunks)

    def _build_factory(self, state_box: dict):
        def handler(request: httpx.Request) -> httpx.Response:
            state_box["calls"].append(
                (request.method, request.url.path, request.headers.get("X-API-Key"))
            )
            if request.url.path != "/api/v1/analytics/summary":
                return httpx.Response(404, json={"detail": f"Unexpected path {request.url.path}"})

            if state_box.get("connect_error"):
                raise httpx.ConnectError("Connection refused", request=request)

            status_code = state_box.get("status_code")
            if status_code == 401:
                return httpx.Response(401, json={"detail": "Invalid API key."})
            if status_code == 403:
                return httpx.Response(403, json={"detail": "Insufficient role permissions."})
            if status_code == 500:
                return httpx.Response(500, json={"detail": "Analytics query failure."})

            payload = state_box.get("payload")
            if payload is None:
                payload = _sample_analytics_summary()
            return httpx.Response(200, json=payload)

        transport = httpx.MockTransport(handler)

        def _factory(base_url=None):
            return SupportAPIClient(
                base_url=base_url or "http://127.0.0.1:8000",
                transport=transport,
            )

        return _factory

    def test_unauthenticated_visitor_makes_zero_analytics_api_calls(self):
        state_box = {"calls": []}
        factory = self._build_factory(state_box)

        with patch("src.ui.components.operational_analytics.get_api_client", side_effect=factory):
            at = AppTest.from_string(_ANALYTICS_STANDALONE_HARNESS)
            at.run()

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(state_box["calls"], [])
        self.assertEqual(len(at.get("plotly_chart")), 0)
        rendered = self._all_rendered_text(at)
        self.assertIn("Staff authentication is required", rendered)
        self.assertNotIn("sentiment", rendered.lower())

    def test_agent_api_fallback_renders_all_six_chart_groups_without_sentiment(self):
        payload = _sample_analytics_summary()
        payload["by_sentiment"] = {"NEGATIVE": 99}  # must be completely ignored
        state_box = {"calls": [], "payload": payload}
        factory = self._build_factory(state_box)

        with patch("src.ui.components.operational_analytics.get_api_client", side_effect=factory):
            at = AppTest.from_string(_ANALYTICS_STANDALONE_HARNESS)
            at.session_state["ui_is_authenticated"] = True
            at.session_state["ui_role"] = ROLE_AGENT
            at.session_state["ui_api_key"] = "agent-analytics-secret-1"
            at.run()

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.metric), 0)
        self.assertEqual(
            state_box["calls"],
            [("GET", "/api/v1/analytics/summary", "agent-analytics-secret-1")],
        )

        charts = at.get("plotly_chart")
        self.assertEqual(len(charts), 7)

        specs = [json.loads(c.proto.spec) for c in charts]
        titles = [spec["layout"]["title"]["text"] for spec in specs]
        self.assertEqual(
            titles,
            [
                "Tickets by Category",
                "Tickets by Priority",
                "Tickets by Department",
                "Tickets by Status",
                "Live SLA Health",
                "Mean Time to Resolution (MTTR) by Category",
                "Mean Time to Resolution (MTTR) by Department",
            ],
        )

        # Canonical priority order CRITICAL -> HIGH -> MEDIUM -> LOW
        prio_spec = specs[1]
        self.assertEqual(prio_spec["data"][0]["x"], ["CRITICAL", "HIGH", "MEDIUM", "LOW"])

        # Canonical SLA health order On Track -> Approaching Deadline -> Breached
        sla_spec = specs[4]
        self.assertEqual(
            sla_spec["data"][0]["x"],
            ["On Track", "Approaching Deadline", "Breached"],
        )

        # MTTR charts carry overall MTTR dashed hline reference
        mttr_cat_spec = specs[5]
        self.assertGreaterEqual(len(mttr_cat_spec["layout"].get("shapes", [])), 1)
        self.assertIn("Overall Avg: 4.25 hrs", mttr_cat_spec["layout"]["annotations"][0]["text"])

        rendered = self._all_rendered_text(at)
        self.assertIn("4.25 hrs", rendered)
        self.assertNotIn("agent-analytics-secret-1", rendered)
        self.assertNotIn("sentiment", rendered.lower())

    def test_supervisor_supplied_summary_reused_without_duplicate_calls_and_refresh_fetches(self):
        supplied = _sample_analytics_summary(total=24, mttr_hours=4.25)
        refreshed_payload = _sample_analytics_summary(total=30, mttr_hours=3.10)
        state_box = {"calls": [], "payload": refreshed_payload}
        factory = self._build_factory(state_box)

        with patch("src.ui.components.operational_analytics.get_api_client", side_effect=factory):
            at = AppTest.from_string(_ANALYTICS_SUPPLIED_SUMMARY_HARNESS)
            at.session_state["ui_is_authenticated"] = True
            at.session_state["ui_role"] = ROLE_SUPERVISOR
            at.session_state["ui_api_key"] = "sup-analytics-secret-2"
            at.session_state["_test_supplied_summary"] = supplied
            at.run()

            # Normal render reuses supplied summary with zero REST calls
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(state_box["calls"], [])
            self.assertEqual(len(at.get("plotly_chart")), 7)
            self.assertIn("4.25 hrs", self._all_rendered_text(at))

            # Unrelated rerun with supplied summary also makes zero REST calls
            at.run()
            self.assertEqual(state_box["calls"], [])

            # Clicking Refresh Analytics calls GET /api/v1/analytics/summary once and renders fresh metrics
            at.button[0].click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(
                state_box["calls"],
                [("GET", "/api/v1/analytics/summary", "sup-analytics-secret-2")],
            )
            self.assertIn("**30** total tickets", self._all_rendered_text(at))
            self.assertIn("3.10 hrs", self._all_rendered_text(at))
            self.assertNotIn("sup-analytics-secret-2", self._all_rendered_text(at))

    def test_empty_database_and_empty_api_response_render_clean_empty_state(self):
        empty_payloads = [
            {},
            {
                "total_tickets": 0,
                "open_tickets": 0,
                "high_critical_open": 0,
                "live_sla_counts": {"ON_TRACK": 0, "APPROACHING_DEADLINE": 0, "BREACHED": 0},
                "by_status": {},
                "by_priority": {},
                "by_department": {},
                "by_category": {},
                "mttr_hours": None,
                "mttr_by_category": {},
                "mttr_by_department": {},
            },
        ]
        for empty_payload in empty_payloads:
            with self.subTest(empty_payload=empty_payload):
                state_box = {"calls": [], "payload": empty_payload}
                factory = self._build_factory(state_box)
                with patch("src.ui.components.operational_analytics.get_api_client", side_effect=factory):
                    at = AppTest.from_string(_ANALYTICS_STANDALONE_HARNESS)
                    at.session_state["ui_is_authenticated"] = True
                    at.session_state["ui_role"] = ROLE_AGENT
                    at.session_state["ui_api_key"] = "agent-key"
                    at.run()

                self.assertEqual(len(at.exception), 0)
                self.assertEqual(len(at.get("plotly_chart")), 0)
                self.assertIn("No operational ticket data recorded yet", self._all_rendered_text(at))

    def test_missing_fields_empty_sla_and_none_or_empty_mttr_handled_safely(self):
        partial_payload = {
            "total_tickets": 7,
            "open_tickets": 7,
            "high_critical_open": 2,
            "by_priority": {"HIGH": 2, "LOW": 5},
            "live_sla_counts": {"ON_TRACK": 0, "APPROACHING_DEADLINE": 0, "BREACHED": 0},
            "mttr_hours": None,
            "mttr_by_category": {},
            "mttr_by_department": {"PAYMENTS": float("nan")},  # invalid MTTR filtered safely
        }
        state_box = {"calls": []}
        factory = self._build_factory(state_box)

        with patch("src.ui.components.operational_analytics.get_api_client", side_effect=factory):
            at = AppTest.from_string(_ANALYTICS_SUPPLIED_SUMMARY_HARNESS)
            at.session_state["ui_is_authenticated"] = True
            at.session_state["ui_role"] = ROLE_AGENT
            at.session_state["ui_api_key"] = "agent-key"
            at.session_state["_test_supplied_summary"] = partial_payload
            at.run()

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(state_box["calls"], [])
        charts = at.get("plotly_chart")
        self.assertEqual(len(charts), 1)  # Only Priority chart has valid data
        prio_spec = json.loads(charts[0].proto.spec)
        self.assertEqual(prio_spec["data"][0]["x"], ["CRITICAL", "HIGH", "MEDIUM", "LOW"])

        rendered = self._all_rendered_text(at)
        self.assertIn("No category distribution data available", rendered)
        self.assertIn("No department distribution data available", rendered)
        self.assertIn("No lifecycle status distribution data available", rendered)
        self.assertIn("No live SLA tracking data available", rendered)
        self.assertIn("Overall MTTR is unavailable", rendered)
        self.assertIn("No resolved tickets available to compute MTTR by category", rendered)
        self.assertIn("No resolved tickets available to compute MTTR by department", rendered)

    def test_invalid_non_mapping_supplied_summary_renders_error(self):
        state_box = {"calls": []}
        factory = self._build_factory(state_box)
        with patch("src.ui.components.operational_analytics.get_api_client", side_effect=factory):
            at = AppTest.from_string(_ANALYTICS_SUPPLIED_SUMMARY_HARNESS)
            at.session_state["ui_is_authenticated"] = True
            at.session_state["ui_role"] = ROLE_AGENT
            at.session_state["ui_api_key"] = "agent-key"
            at.session_state["_test_supplied_summary"] = ["invalid-list"]
            at.run()

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(state_box["calls"], [])
        self.assertEqual(len(at.get("plotly_chart")), 0)
        self.assertIn("unexpected analytics summary payload format", self._all_rendered_text(at))

    def test_error_handling_401_403_500_and_connection_error(self):
        error_cases = [
            ({"status_code": 401}, "401"),
            ({"status_code": 403}, "403"),
            ({"status_code": 500}, "Backend server error (500)"),
            ({"connect_error": True}, "Unable to reach FastAPI backend"),
        ]
        for flags, expected_text in error_cases:
            with self.subTest(expected_text=expected_text):
                state_box = {"calls": [], **flags}
                factory = self._build_factory(state_box)
                with patch("src.ui.components.operational_analytics.get_api_client", side_effect=factory):
                    at = AppTest.from_string(_ANALYTICS_STANDALONE_HARNESS)
                    at.session_state["ui_is_authenticated"] = True
                    at.session_state["ui_role"] = ROLE_AGENT
                    at.session_state["ui_api_key"] = "secret-key-not-leaked"
                    at.run()

                self.assertEqual(len(at.exception), 0)
                rendered = self._all_rendered_text(at)
                self.assertIn(expected_text, rendered)
                self.assertNotIn("secret-key-not-leaked", rendered)
                self.assertEqual(len(at.get("plotly_chart")), 0)

    def test_adr0006_import_isolation_in_clean_subprocess(self):
        script = "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {str(ROOT)!r})",
                "import src.ui.components.operational_analytics",
                "forbidden_prefixes = (",
                "    'src.database',",
                "    'src.services',",
                "    'src.ml',",
                "    'src.core.config',",
                "    'src.schemas',",
                "    'sqlalchemy',",
                "    'psycopg2',",
                ")",
                "leaks = [",
                "    mod for mod in sys.modules",
                "    if mod == 'sqlalchemy' or mod == 'psycopg2' or any(",
                "        mod == prefix or mod.startswith(prefix + '.')",
                "        for prefix in forbidden_prefixes",
                "    )",
                "]",
                "assert not leaks, f'ADR 0006 isolation violated: {leaks}'",
                "print('OPERATIONAL_ANALYTICS_ISOLATION_OK')",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("OPERATIONAL_ANALYTICS_ISOLATION_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
