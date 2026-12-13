"""Unit and ADR 0006 isolation tests for customer_portal helpers (Phase 7 Step 7.3.1)."""

from datetime import datetime, timezone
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
from src.ui.components.customer_portal import (
    CHANNEL_OPTIONS,
    format_status_lookup_summary,
    format_submission_confirmation,
    validate_status_lookup_inputs,
    validate_ticket_submission_inputs,
)


class TestCustomerPortalHelpers(unittest.TestCase):
    def test_valid_ticket_submission_normalization(self):
        payload, errors = validate_ticket_submission_inputs(
            customer_name="  Rahul Kumar  ",
            customer_email="  Rahul.Kumar@Example.COM ",
            customer_phone="   ",
            subject="  Charged twice ORD-88123  ",
            description="  I was charged twice on my card. ",
            channel=" email ",
        )
        self.assertEqual(errors, [])
        self.assertEqual(payload["customer_name"], "Rahul Kumar")
        self.assertEqual(payload["customer_email"], "rahul.kumar@example.com")
        self.assertIsNone(payload["customer_phone"])
        self.assertEqual(payload["subject"], "Charged twice ORD-88123")
        self.assertEqual(payload["description"], "I was charged twice on my card.")
        self.assertEqual(payload["channel"], "EMAIL")
        self.assertIsNone(payload["priority_override"])

        for ch in CHANNEL_OPTIONS:
            p_ch, err_ch = validate_ticket_submission_inputs(
                customer_name="Priya",
                customer_email="priya@example.com",
                subject="Order update",
                description="Checking shipment",
                channel=ch.lower(),
                customer_phone=" +91-9876543210 ",
                priority_override=" high ",
                allow_priority_override=True,
            )
            self.assertEqual(err_ch, [])
            self.assertEqual(p_ch["channel"], ch)
            self.assertEqual(p_ch["customer_phone"], "+91-9876543210")
            self.assertEqual(p_ch["priority_override"], "HIGH")

    def test_priority_override_role_guard_public_agent_and_supervisor(self):
        # 1. Public customer (default allow_priority_override=False): rejected and omitted
        pub_payload, pub_errors = validate_ticket_submission_inputs(
            customer_name="Public User",
            customer_email="public@example.com",
            subject="Need refund",
            description="Please refund order ORD-1001.",
            priority_override="HIGH",
        )
        self.assertEqual(len(pub_errors), 1)
        self.assertIn("Supervisor", pub_errors[0])
        self.assertIsNone(pub_payload["priority_override"])

        # 2. Authenticated Agent (allow_priority_override=False): rejected and omitted
        agent_payload, agent_errors = validate_ticket_submission_inputs(
            customer_name="Agent Intake",
            customer_email="caller@example.com",
            subject="Login issue",
            description="Caller cannot reset password.",
            priority_override="CRITICAL",
            allow_priority_override=False,
        )
        self.assertEqual(len(agent_errors), 1)
        self.assertIn("Supervisor", agent_errors[0])
        self.assertIsNone(agent_payload["priority_override"])

        # Blank override remains allowed/ignored cleanly for public/Agent
        blank_payload, blank_errors = validate_ticket_submission_inputs(
            customer_name="Public User",
            customer_email="public@example.com",
            subject="Need help",
            description="Order status inquiry.",
            priority_override="   ",
        )
        self.assertEqual(blank_errors, [])
        self.assertIsNone(blank_payload["priority_override"])

        # 3. Authenticated Supervisor (allow_priority_override=True): accepted & normalized
        sup_payload, sup_errors = validate_ticket_submission_inputs(
            customer_name="Enterprise VIP",
            customer_email="vip@example.com",
            subject="Production outage",
            description="API gateway unreachable.",
            priority_override=" critical ",
            allow_priority_override=True,
        )
        self.assertEqual(sup_errors, [])
        self.assertEqual(sup_payload["priority_override"], "CRITICAL")

    def test_invalid_ticket_submission_inputs_and_punctuation_rejection(self):
        # Empty / invalid email / bad channel / bad phone / bad override
        _, errs = validate_ticket_submission_inputs(
            customer_name="   ",
            customer_email="not-an-email",
            customer_phone="1" * 31,
            subject="   ",
            description="",
            channel="SMS",
            priority_override="URGENT",
            allow_priority_override=True,
        )
        self.assertGreaterEqual(len(errs), 7)

        # Length upper bounds
        _, len_errs = validate_ticket_submission_inputs(
            customer_name="A" * 151,
            customer_email=f"{'a' * 250}@x.com",
            subject="S" * 256,
            description="D" * 10001,
            channel="WEB",
        )
        self.assertEqual(len(len_errs), 4)

        # Punctuation-only or underscore-only rejection
        for subj, desc in [("???", "!!! --- ..."), ("___", "###")]:
            with self.subTest(subj=subj, desc=desc):
                _, punc_errs = validate_ticket_submission_inputs(
                    customer_name="Alex",
                    customer_email="alex@example.com",
                    subject=subj,
                    description=desc,
                    channel="WEB",
                )
                self.assertEqual(len(punc_errs), 1)
                self.assertIn("alphanumeric content", punc_errs[0])

    def test_status_lookup_validation_valid_and_malformed(self):
        payload, errors = validate_status_lookup_inputs(
            ticket_number="  cs-10482  ",
            customer_email="  Alice@Example.ORG ",
        )
        self.assertEqual(errors, [])
        self.assertEqual(payload["ticket_number"], "CS-10482")
        self.assertEqual(payload["customer_email"], "alice@example.org")

        for bad_tkt in ("", "10482", "TKT-10482", "CS-", "CS-ABC", "CS-1" * 15):
            with self.subTest(bad_tkt=bad_tkt):
                _, err_t = validate_status_lookup_inputs(
                    ticket_number=bad_tkt,
                    customer_email="alice@example.org",
                )
                self.assertGreaterEqual(len(err_t), 1)

        _, err_mail = validate_status_lookup_inputs(
            ticket_number="CS-10001",
            customer_email="bad-email",
        )
        self.assertEqual(len(err_mail), 1)

    def test_format_submission_confirmation_excludes_internal_ml_pii_and_events(self):
        now = datetime(2026, 12, 9, 1, 0, tzinfo=timezone.utc)
        raw_ticket_detail = {
            "id": 99,
            "ticket_number": "cs-10482",
            "customer_id": 7,
            "customer": {"id": 7, "name": "Rahul", "email": "rahul@example.com", "phone": "999"},
            "subject": "Double charge ORD-88123",
            "description": "Charged twice",
            "channel": "web",
            "predicted_category": "PAYMENT",
            "predicted_priority": "HIGH",
            "priority": "HIGH",
            "department": "PAYMENTS",
            "category_confidence": 0.94,
            "priority_confidence": 0.89,
            "requires_human_review": False,
            "inference_latency_ms": 8.4,
            "status": "OPEN",
            "assigned_to": "Agent_Priya",
            "sla_status": "ON_TRACK",
            "sla_response_deadline": "2026-12-09T05:00:00+00:00",
            "sla_resolution_deadline": "2026-12-09T13:00:00+00:00",
            "llm_summary": "Internal summary",
            "suggested_response": "Internal draft",
            "events": [{"event_type": "TICKET_CREATED"}],
            "messages": [{"sender_type": "CUSTOMER", "message_body": "Charged twice"}],
            "created_at": "2026-12-09T01:00:00+00:00",
            "sentiment": "NEGATIVE",
        }

        formatted = format_submission_confirmation(raw_ticket_detail, now=now)
        self.assertEqual(formatted["ticket_number"], "CS-10482")
        self.assertEqual(formatted["status"], "OPEN")
        self.assertEqual(formatted["priority"], "HIGH")
        self.assertEqual(formatted["department"], "PAYMENTS")
        self.assertEqual(formatted["sla_countdown"], "12h remaining")
        self.assertEqual(formatted["sla_response_deadline_display"], "2026-12-09 05:00 UTC")
        self.assertEqual(formatted["sla_resolution_deadline_display"], "2026-12-09 13:00 UTC")
        self.assertEqual(formatted["created_at_display"], "2026-12-09 01:00 UTC")

        forbidden_keys = {
            "customer_id",
            "customer",
            "predicted_category",
            "predicted_priority",
            "category_confidence",
            "priority_confidence",
            "requires_human_review",
            "inference_latency_ms",
            "assigned_to",
            "llm_summary",
            "suggested_response",
            "events",
            "messages",
            "sentiment",
        }
        self.assertTrue(forbidden_keys.isdisjoint(formatted.keys()))

    def test_format_status_lookup_summary_strictly_matches_sanitized_schema(self):
        now = datetime(2026, 12, 9, 4, 0, tzinfo=timezone.utc)
        raw_status = {
            "ticket_number": "CS-10482",
            "subject": "Double charge ORD-88123",
            "channel": "WEB",
            "status": "IN_PROGRESS",
            "priority": "CRITICAL",
            "department": "PAYMENTS",
            "sla_status": "APPROACHING_DEADLINE",
            "sla_response_deadline": "2026-12-09T02:00:00+00:00",
            "sla_resolution_deadline": "2026-12-09T05:00:00+00:00",
            "first_responded_at": "2026-12-09T01:30:00+00:00",
            "resolved_at": None,
            "assigned_to": "LeakCheck",
            "llm_summary": "Should not pass through",
        }

        summary = format_status_lookup_summary(raw_status, now=now)
        self.assertEqual(summary["ticket_number"], "CS-10482")
        self.assertEqual(summary["status"], "IN_PROGRESS")
        self.assertEqual(summary["sla_status"], "APPROACHING_DEADLINE")
        self.assertIn("Approaching SLA", summary["sla_badge_text"])
        self.assertEqual(summary["sla_countdown"], "1h remaining")
        self.assertEqual(summary["first_responded_at_display"], "2026-12-09 01:30 UTC")
        self.assertEqual(summary["resolved_at_display"], "Pending")
        self.assertNotIn("assigned_to", summary)
        self.assertNotIn("llm_summary", summary)
        self.assertFalse(any("sentiment" in k.lower() for k in summary.keys()))

        # Resolved status freezes SLA countdown
        resolved = format_status_lookup_summary(
            {
                **raw_status,
                "status": "RESOLVED",
                "sla_status": "ON_TRACK",
                "resolved_at": "2026-12-09T03:00:00+00:00",
            },
            now=now,
        )
        self.assertEqual(resolved["sla_countdown"], "SLA Met (Frozen)")
        self.assertEqual(resolved["resolved_at_display"], "2026-12-09 03:00 UTC")

        # Direct active BREACHED and resolved BREACHED coverage via portal formatters
        active_breached = format_status_lookup_summary(
            {
                **raw_status,
                "status": "ESCALATED",
                "sla_status": "BREACHED",
                "sla_resolution_deadline": "2026-12-09T02:30:00+00:00",
                "resolved_at": None,
            },
            now=now,
        )
        self.assertEqual(active_breached["sla_countdown"], "Overdue by 1h 30m")
        self.assertEqual(
            active_breached["sla_badge_text"],
            "🔴 SLA Breached — Overdue by 1h 30m",
        )

        frozen_breached = format_submission_confirmation(
            {
                **raw_status,
                "status": "RESOLVED",
                "sla_status": "BREACHED",
                "sla_resolution_deadline": "2026-12-09T02:30:00+00:00",
                "resolved_at": "2026-12-09T03:45:00+00:00",
                "created_at": "2026-12-09T00:00:00+00:00",
            },
            now=now,
        )
        self.assertEqual(frozen_breached["sla_countdown"], "SLA Breached (Frozen)")
        self.assertEqual(
            frozen_breached["sla_badge_text"],
            "🔴 SLA Breached — SLA Breached (Frozen)",
        )

        with self.assertRaises(ValueError):
            format_submission_confirmation({"status": "OPEN"})
        with self.assertRaises(ValueError):
            format_status_lookup_summary(["not-a-dict"])  # type: ignore[arg-type]

    def test_adr0006_customer_portal_import_isolation(self):
        script = "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {str(ROOT)!r})",
                "import src.ui.components.customer_portal",
                "forbidden = (",
                "    'src.database',",
                "    'src.services',",
                "    'src.ml',",
                "    'src.core.config',",
                "    'src.schemas',",
                "    'sqlalchemy',",
                "    'psycopg2',",
                ")",
                "leaks = [",
                "    m for m in sys.modules",
                "    if any(m == p or m.startswith(p + '.') for p in forbidden)",
                "]",
                "assert not leaks, f'Isolation check failed: {leaks}'",
                "print('PORTAL_HELPER_ISOLATION_OK')",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("PORTAL_HELPER_ISOLATION_OK", proc.stdout)


_SUBMIT_VIEW_HARNESS = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
from src.ui.components.customer_portal import render_submit_ticket_view
render_submit_ticket_view()
"""


class TestSubmitTicketStreamlitView(unittest.TestCase):
    @staticmethod
    def _all_rendered_text(at: AppTest) -> str:
        chunks: list[str] = []
        for group in (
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

    def _build_factory(self, state_box: dict):
        def handler(request: httpx.Request) -> httpx.Response:
            body_text = request.content.decode("utf-8") if request.content else "{}"
            state_box["calls"].append(
                {
                    "method": request.method,
                    "path": request.url.path,
                    "headers": {k.lower(): v for k, v in request.headers.items()},
                    "json": json.loads(body_text),
                }
            )
            if state_box.get("raise_connect_error"):
                raise httpx.ConnectError("backend down", request=request)
            if state_box.get("status_code", 201) >= 400:
                return httpx.Response(
                    state_box["status_code"],
                    json={"detail": state_box.get("error_detail", "Server error")},
                )
            return httpx.Response(
                201,
                json={
                    "id": 42,
                    "ticket_number": "CS-10482",
                    "customer_id": 9,
                    "customer": {
                        "id": 9,
                        "name": "Rahul Kumar",
                        "email": "rahul@example.com",
                        "phone": None,
                    },
                    "subject": "Double charge ORD-88123",
                    "description": "Charged twice on my Visa card.",
                    "channel": "EMAIL",
                    "predicted_category": "PAYMENT",
                    "predicted_priority": "HIGH",
                    "priority": "HIGH",
                    "priority_override": None,
                    "department": "PAYMENTS",
                    "category_confidence": 0.9412,
                    "priority_confidence": 0.8875,
                    "requires_human_review": True,
                    "inference_latency_ms": 12.34,
                    "status": "OPEN",
                    "assigned_to": "Secret_Internal_Agent",
                    "sla_status": "ON_TRACK",
                    "sla_response_deadline": "2026-12-09T06:00:00+00:00",
                    "sla_resolution_deadline": "2026-12-09T14:00:00+00:00",
                    "llm_summary": "Internal LLM executive summary",
                    "suggested_response": "Internal suggested draft reply",
                    "events": [{"event_type": "TICKET_CREATED"}],
                    "messages": [{"sender_type": "CUSTOMER", "message_body": "Charged twice"}],
                    "created_at": "2026-12-09T02:00:00+00:00",
                },
            )

        transport = httpx.MockTransport(handler)

        def _factory(base_url=None):
            return SupportAPIClient(
                base_url=base_url or "http://127.0.0.1:8000",
                transport=transport,
            )

        return _factory

    def test_form_rendering_validation_success_confirmation_and_reset(self):
        state_box = {"calls": []}
        factory = self._build_factory(state_box)

        with patch("src.ui.components.customer_portal.get_api_client", side_effect=factory):
            at = AppTest.from_string(_SUBMIT_VIEW_HARNESS)
            at.run()

            # Public form renders expected fields and NO priority_override selector
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(at.text_input), 4)  # Name, Email, Phone, Subject
            self.assertEqual(len(at.text_area), 1)   # Description
            self.assertEqual(len(at.selectbox), 1)   # Channel only (no priority override)
            self.assertEqual(list(at.selectbox[0].options), ["WEB", "EMAIL", "CHAT", "WHATSAPP"])

            # 1. Invalid / punctuation-only submission stops locally without HTTP call
            at.text_input[0].input("Rahul Kumar")
            at.text_input[1].input("bad-email")
            at.text_input[3].input("???")
            at.text_area[0].input("!!!")
            at.button[0].click().run()

            self.assertEqual(len(state_box["calls"]), 0)
            err_text = self._all_rendered_text(at)
            self.assertIn("valid email address", err_text)
            self.assertIn("alphanumeric content", err_text)

            # 2. Valid inputs succeed, submit via REST, reset form, show customer-safe confirmation
            at.text_input[0].input("  Rahul Kumar ")
            at.text_input[1].input("  RAHUL@Example.com ")
            at.text_input[2].input("   ")
            at.selectbox[0].set_value("EMAIL")
            at.text_input[3].input("Double charge ORD-88123")
            at.text_area[0].input("Charged twice on my Visa card.")
            at.button[0].click().run()

            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(state_box["calls"]), 1)
            call = state_box["calls"][0]
            self.assertEqual((call["method"], call["path"]), ("POST", "/api/v1/tickets"))
            self.assertNotIn("x-api-key", call["headers"])
            self.assertNotIn("priority_override", call["json"])
            self.assertNotIn("customer_phone", call["json"])
            self.assertEqual(call["json"]["customer_email"], "rahul@example.com")
            self.assertEqual(call["json"]["channel"], "EMAIL")

            # Confirmation metrics displayed with allow-listed fields only
            metric_map = {m.label: m.value for m in at.metric}
            self.assertEqual(
                metric_map,
                {
                    "Tracking ID": "CS-10482",
                    "Status": "OPEN",
                    "Department": "PAYMENTS",
                    "Priority": "🟠 High",
                },
            )
            rendered = self._all_rendered_text(at)
            self.assertIn("CS-10482", rendered)
            for forbidden_substr in (
                "0.9412",
                "0.8875",
                "12.34",
                "Secret_Internal_Agent",
                "Internal LLM executive summary",
                "Internal suggested draft reply",
                "TICKET_CREATED",
                "rahul@example.com",
            ):
                self.assertNotIn(forbidden_substr, rendered)

            # Form inputs cleared after success while confirmation stays visible
            self.assertEqual(at.session_state["_customer_submit_form_version"], 1)
            self.assertEqual(at.text_input[0].value, "")
            self.assertEqual(at.text_input[1].value, "")
            self.assertEqual(at.text_input[3].value, "")
            self.assertEqual(at.text_area[0].value, "")
            self.assertEqual(at.selectbox[0].value, "WEB")

    def test_api_failure_preserves_inputs_and_duplicate_guards_block_double_submit(self):
        state_box = {"calls": [], "status_code": 500, "error_detail": "Database outage"}
        factory = self._build_factory(state_box)

        with patch("src.ui.components.customer_portal.get_api_client", side_effect=factory):
            at = AppTest.from_string(_SUBMIT_VIEW_HARNESS)
            at.run()

            at.text_input[0].input("Alice")
            at.text_input[1].input("alice@example.com")
            at.text_input[3].input("Delayed parcel")
            at.text_area[0].input("Package ORD-77123 has not moved.")
            at.button[0].click().run()

            self.assertEqual(len(state_box["calls"]), 1)
            self.assertIsNone(at.session_state["ui_last_created_ticket"])
            self.assertIn("Server error (500)", self._all_rendered_text(at))
            # Form did NOT reset on failure so user can retry without retyping
            self.assertEqual(at.session_state["_customer_submit_form_version"], 0)
            self.assertEqual(at.text_input[3].value, "Delayed parcel")

            # Connection error also handled gracefully
            state_box["raise_connect_error"] = True
            at.button[0].click().run()
            self.assertEqual(len(state_box["calls"]), 2)
            self.assertIn("Unable to reach the support API", self._all_rendered_text(at))

            # Duplicate-submission protection: in-flight disables submit and blocks API call
            state_box["raise_connect_error"] = False
            at.session_state["_customer_submit_in_flight"] = True
            at.run()
            self.assertTrue(at.button[0].disabled)
            self.assertIn("already in progress", self._all_rendered_text(at))

            # Consumed version guard blocks duplicate submit without calling API
            at.session_state["_customer_submit_in_flight"] = False
            at.session_state["_customer_submit_consumed_version"] = 0
            at.run()
            at.button[0].click().run()
            self.assertEqual(len(state_box["calls"]), 2)
            self.assertIn("Duplicate submission prevented", self._all_rendered_text(at))


_STATUS_VIEW_HARNESS = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
from src.ui.components.customer_portal import render_track_ticket_status_view
render_track_ticket_status_view()
"""


class TestTrackTicketStatusStreamlitView(unittest.TestCase):
    @staticmethod
    def _all_rendered_text(at: AppTest) -> str:
        chunks: list[str] = []
        for group in (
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

    def _build_status_factory(self, state_box: dict):
        def handler(request: httpx.Request) -> httpx.Response:
            body_text = request.content.decode("utf-8") if request.content else "{}"
            body = json.loads(body_text)
            state_box["calls"].append(
                {
                    "method": request.method,
                    "path": request.url.path,
                    "headers": {k.lower(): v for k, v in request.headers.items()},
                    "json": body,
                }
            )
            if state_box.get("raise_connect_error"):
                raise httpx.ConnectError("backend offline", request=request)
            if state_box.get("force_status"):
                return httpx.Response(
                    state_box["force_status"],
                    json={"detail": state_box.get("error_detail", "Error")},
                    headers=state_box.get("headers", {}),
                )
            # Simulate real uniform 404 for both missing ticket and email mismatch
            if (
                body.get("ticket_number") != "CS-10482"
                or body.get("customer_email") != "rahul@example.com"
            ):
                return httpx.Response(
                    404,
                    json={"detail": "Ticket not found for the provided credentials."},
                )
            return httpx.Response(200, json=state_box["ok_payload"])

        transport = httpx.MockTransport(handler)

        def _factory(base_url=None):
            return SupportAPIClient(
                base_url=base_url or "http://127.0.0.1:8000",
                transport=transport,
            )

        return _factory

    def test_status_lookup_validation_success_neutral_404_and_clear(self):
        state_box = {
            "calls": [],
            "ok_payload": {
                "ticket_number": "CS-10482",
                "subject": "Double charge ORD-88123",
                "channel": "WEB",
                "status": "IN_PROGRESS",
                "priority": "HIGH",
                "department": "PAYMENTS",
                "sla_status": "APPROACHING_DEADLINE",
                "sla_response_deadline": "2026-12-09T04:00:00+00:00",
                "sla_resolution_deadline": "2099-12-09T12:00:00+00:00",
                "first_responded_at": "2026-12-09T02:15:00+00:00",
                "resolved_at": None,
            },
        }
        factory = self._build_status_factory(state_box)

        with patch("src.ui.components.customer_portal.get_api_client", side_effect=factory):
            at = AppTest.from_string(_STATUS_VIEW_HARNESS)
            at.run()

            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(at.text_input), 2)  # Ticket Number, Customer Email

            # 1. Invalid inputs rejected client-side without calling API; inputs preserved
            at.text_input[0].input("BAD-1")
            at.text_input[1].input("not-an-email")
            at.button[0].click().run()

            self.assertEqual(len(state_box["calls"]), 0)
            err_text = self._all_rendered_text(at)
            self.assertIn("CS-XXXXX format", err_text)
            self.assertIn("valid email address", err_text)
            self.assertEqual(at.text_input[0].value, "BAD-1")
            self.assertEqual(at.text_input[1].value, "not-an-email")

            # 2. Valid credentials normalize, call POST /api/v1/tickets/status cleanly, render summary
            at.text_input[0].input("  cs-10482  ")
            at.text_input[1].input("  Rahul@Example.COM ")
            at.button[0].click().run()

            self.assertEqual(len(state_box["calls"]), 1)
            call = state_box["calls"][0]
            self.assertEqual((call["method"], call["path"]), ("POST", "/api/v1/tickets/status"))
            self.assertNotIn("x-api-key", call["headers"])
            self.assertEqual(
                call["json"],
                {"ticket_number": "CS-10482", "customer_email": "rahul@example.com"},
            )
            metric_map = {m.label: m.value for m in at.metric}
            self.assertEqual(
                metric_map,
                {
                    "Ticket Number": "CS-10482",
                    "Status": "IN_PROGRESS",
                    "Department": "PAYMENTS",
                    "Priority": "🟠 High",
                },
            )
            rendered = self._all_rendered_text(at)
            self.assertIn("Approaching SLA", rendered)
            self.assertIn("2026-12-09 02:15 UTC", rendered)
            self.assertIn("Pending", rendered)

            # 3. Neutral 404 identical for email mismatch and missing ticket; preserves inputs & clears old card
            at.text_input[0].input("CS-10482")
            at.text_input[1].input("wrong@example.com")
            at.button[0].click().run()
            mismatch_msg = [str(w.value) for w in at.warning]
            self.assertIsNone(at.session_state["ui_last_customer_status"])
            self.assertEqual(len(at.metric), 0)
            self.assertEqual(at.text_input[1].value, "wrong@example.com")

            at.text_input[0].input("CS-99999")
            at.text_input[1].input("rahul@example.com")
            at.button[0].click().run()
            missing_msg = [str(w.value) for w in at.warning]
            self.assertEqual(mismatch_msg, missing_msg)
            self.assertIn("No matching ticket was found", missing_msg[0])

            # 4. Success + Clear Status Result resets card and inputs
            at.text_input[0].input("CS-10482")
            at.text_input[1].input("rahul@example.com")
            at.button[0].click().run()
            self.assertIsNotNone(at.session_state["ui_last_customer_status"])
            at.button[1].click().run()  # Clear Status Result
            self.assertIsNone(at.session_state["ui_last_customer_status"])
            self.assertEqual(at.text_input[0].value, "")
            self.assertEqual(at.text_input[1].value, "")

    def test_status_lookup_rate_limit_errors_sla_states_and_duplicate_guard(self):
        state_box = {
            "calls": [],
            "ok_payload": {
                "ticket_number": "CS-10482",
                "subject": "System outage",
                "channel": "CHAT",
                "status": "OPEN",
                "priority": "CRITICAL",
                "department": "TECHNICAL",
                "sla_status": "ON_TRACK",
                "sla_response_deadline": "2099-12-09T03:00:00+00:00",
                "sla_resolution_deadline": "2099-12-09T06:00:00+00:00",
                "first_responded_at": None,
                "resolved_at": None,
            },
        }
        factory = self._build_status_factory(state_box)

        with patch("src.ui.components.customer_portal.get_api_client", side_effect=factory):
            at = AppTest.from_string(_STATUS_VIEW_HARNESS)
            at.run()

            # Check ON_TRACK, active BREACHED, and frozen RESOLVED/CLOSED SLA states
            sla_cases = [
                ("OPEN", "ON_TRACK", "2099-12-09T06:00:00+00:00", None, "On Track"),
                ("ESCALATED", "BREACHED", "2020-01-01T00:00:00+00:00", None, "Overdue by"),
                ("RESOLVED", "ON_TRACK", "2026-12-09T06:00:00+00:00", "2026-12-09T03:00:00+00:00", "SLA Met (Frozen)"),
                ("CLOSED", "BREACHED", "2026-12-09T02:00:00+00:00", "2026-12-09T03:00:00+00:00", "SLA Breached (Frozen)"),
            ]
            for st_val, sla_val, res_dl, res_at, expected_text in sla_cases:
                with self.subTest(status=st_val, sla_status=sla_val):
                    state_box["ok_payload"] = {
                        **state_box["ok_payload"],
                        "status": st_val,
                        "sla_status": sla_val,
                        "sla_resolution_deadline": res_dl,
                        "resolved_at": res_at,
                    }
                    at.text_input[0].input("CS-10482")
                    at.text_input[1].input("rahul@example.com")
                    at.button[0].click().run()
                    self.assertIn(expected_text, self._all_rendered_text(at))

            # HTTP 429 rate limit respects Retry-After and preserves inputs
            state_box["force_status"] = 429
            state_box["error_detail"] = "Rate limit exceeded."
            state_box["headers"] = {"Retry-After": "45"}
            at.button[0].click().run()
            warn_text = "\n".join(str(w.value) for w in at.warning)
            self.assertIn("429", warn_text)
            self.assertIn("45s", warn_text)
            self.assertEqual(at.text_input[0].value, "CS-10482")
            self.assertEqual(at.text_input[1].value, "rahul@example.com")

            # HTTP 500 & Connection failure handling preserve entered inputs
            state_box["force_status"] = 500
            state_box["headers"] = {}
            at.button[0].click().run()
            self.assertIn("Server error (500)", self._all_rendered_text(at))

            state_box["force_status"] = None
            state_box["raise_connect_error"] = True
            at.button[0].click().run()
            self.assertIn("Unable to reach the support API", self._all_rendered_text(at))
            self.assertEqual(at.text_input[0].value, "CS-10482")

            # In-flight duplicate-request guard disables button and makes zero extra calls
            calls_before_inflight = len(state_box["calls"])
            state_box["raise_connect_error"] = False
            at.session_state["_customer_status_in_flight"] = True
            at.run()
            self.assertTrue(at.button[0].disabled)
            self.assertIn("already in progress", self._all_rendered_text(at))
            self.assertEqual(len(state_box["calls"]), calls_before_inflight)


if __name__ == "__main__":
    unittest.main(verbosity=2)
