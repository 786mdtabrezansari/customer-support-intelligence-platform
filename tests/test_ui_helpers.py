"""Unit tests for src/ui/state.py and src/ui/components/sla_badges.py (Phase 7 Step 7.1)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.api_client import APIConnectionError, APIUnauthorizedError, SupportAPIClient
from src.ui.components.sla_badges import (
    format_human_review_badge,
    format_priority_badge_text,
    format_sla_badge_text,
    format_sla_countdown,
    render_sla_badge_html,
)
from src.ui.state import (
    ROLE_AGENT,
    ROLE_SUPERVISOR,
    clear_ticket_draft,
    get_ticket_draft,
    init_session_state,
    is_authenticated,
    is_supervisor_view,
    set_ticket_draft,
    sign_in_staff,
    sign_out_staff,
    update_api_base_url,
)


class TestUIStateHelpers(unittest.TestCase):
    def test_init_session_state_is_idempotent(self):
        state: dict = {}
        init_session_state(state)
        self.assertFalse(state["ui_is_authenticated"])
        self.assertEqual(state["ui_role"], ROLE_AGENT)
        self.assertEqual(state["ui_api_key"], "")
        self.assertEqual(state["ui_llm_drafts"], {})

        state["ui_selected_ticket"] = "TKT-123"
        init_session_state(state)
        self.assertEqual(state["ui_selected_ticket"], "TKT-123")

        # Legacy 6-key session backfills missing filter/pagination keys without overwriting existing values
        legacy_state: dict = {
            "ui_workbench_filters": {
                "status": "OPEN",
                "priority": "HIGH",
                "department": None,
                "sla_status": "BREACHED",
                "requires_human_review": True,
                "search": "ORD-88",
            }
        }
        init_session_state(legacy_state)
        self.assertEqual(legacy_state["ui_workbench_filters"]["status"], "OPEN")
        self.assertEqual(legacy_state["ui_workbench_filters"]["priority"], "HIGH")
        self.assertEqual(legacy_state["ui_workbench_filters"]["sla_status"], "BREACHED")
        self.assertTrue(legacy_state["ui_workbench_filters"]["requires_human_review"])
        self.assertEqual(legacy_state["ui_workbench_filters"]["search"], "ORD-88")
        self.assertIsNone(legacy_state["ui_workbench_filters"]["customer_id"])
        self.assertIsNone(legacy_state["ui_workbench_filters"]["assigned_to"])
        self.assertEqual(legacy_state["ui_workbench_filters"]["limit"], 25)
        self.assertEqual(legacy_state["ui_workbench_filters"]["offset"], 0)
        # Idempotent re-initialization
        init_session_state(legacy_state)
        self.assertEqual(legacy_state["ui_workbench_filters"]["status"], "OPEN")
        self.assertEqual(legacy_state["ui_workbench_filters"]["limit"], 25)

    def test_sign_in_validates_key_against_backend_before_authenticating(self):
        def ok_handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/api/v1/analytics/summary")
            self.assertEqual(request.headers.get("X-API-Key"), "valid-sup-key")
            return httpx.Response(200, json={"total_tickets": 12})

        state: dict = {}
        with SupportAPIClient(transport=httpx.MockTransport(ok_handler)) as client:
            summary = sign_in_staff(
                client,
                api_key="  valid-sup-key  ",
                role="supervisor",
                staff_name="Priya",
                state=state,
            )

        self.assertEqual(summary["total_tickets"], 12)
        self.assertTrue(is_authenticated(state=state))
        self.assertTrue(is_supervisor_view(state=state))
        self.assertEqual(state["ui_api_key"], "valid-sup-key")
        self.assertEqual(state["ui_staff_name"], "Priya")

    def test_sign_in_rejection_on_401_or_connection_error(self):
        state: dict = {}

        def reject_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"detail": "Invalid API key."})

        with SupportAPIClient(transport=httpx.MockTransport(reject_handler)) as client:
            with self.assertRaises(APIUnauthorizedError):
                sign_in_staff(
                    client,
                    api_key="wrong-key",
                    role=ROLE_SUPERVISOR,
                    state=state,
                )
        self.assertFalse(is_authenticated(state=state))
        self.assertFalse(is_supervisor_view(state=state))
        self.assertEqual(state["ui_api_key"], "")

        def offline_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline", request=request)

        with SupportAPIClient(transport=httpx.MockTransport(offline_handler)) as client:
            with self.assertRaises(APIConnectionError):
                sign_in_staff(client, api_key="any-key", role=ROLE_AGENT, state=state)
        self.assertFalse(is_authenticated(state=state))

        with SupportAPIClient(transport=httpx.MockTransport(reject_handler)) as client:
            with self.assertRaises(ValueError):
                sign_in_staff(client, api_key="k", role="ADMIN", state=state)

    def test_sign_out_clears_secrets_and_drafts_preserving_base_url(self):
        state: dict = {}
        update_api_base_url("https://api.example.com/", state=state)
        state["ui_is_authenticated"] = True
        state["ui_role"] = ROLE_SUPERVISOR
        state["ui_api_key"] = "sup-secret-123"
        state["ui_staff_name"] = "Supervisor"
        state["ui_selected_ticket"] = "TKT-99"
        state["ui_selected_ticket_detail"] = {"ticket_number": "TKT-99"}
        state["_workbench_action_in_flight"] = True
        state["workbench_reply_TKT-99"] = "Buffered widget reply"
        state["workbench_lifecycle_assign_TKT-99_v0"] = "Agent_Priya"
        state["workbench_lifecycle_resolve_TKT-99_v0"] = "Resolved note"
        state["ui_last_customer_status"] = {"ticket_number": "TKT-99"}
        set_ticket_draft("TKT-99", "Draft response for ticket 99", state=state)

        sign_out_staff(state=state)
        self.assertEqual(state["ui_api_base_url"], "https://api.example.com")
        self.assertFalse(state["ui_is_authenticated"])
        self.assertEqual(state["ui_role"], ROLE_AGENT)
        self.assertEqual(state["ui_api_key"], "")
        self.assertEqual(state["ui_staff_name"], "")
        self.assertIsNone(state["ui_selected_ticket"])
        self.assertIsNone(state["ui_selected_ticket_detail"])
        self.assertNotIn("_workbench_action_in_flight", state)
        self.assertNotIn("workbench_reply_TKT-99", state)
        self.assertNotIn("workbench_lifecycle_assign_TKT-99_v0", state)
        self.assertNotIn("workbench_lifecycle_resolve_TKT-99_v0", state)
        self.assertIsNone(state["ui_last_customer_status"])
        self.assertEqual(state["ui_llm_drafts"], {})

    def test_per_ticket_draft_isolation(self):
        state: dict = {}
        set_ticket_draft("TKT-1", "Reply one", state=state)
        set_ticket_draft("TKT-2", "Reply two", state=state)
        self.assertEqual(get_ticket_draft("TKT-1", state=state), "Reply one")
        self.assertEqual(get_ticket_draft("TKT-2", state=state), "Reply two")
        clear_ticket_draft("TKT-1", state=state)
        self.assertEqual(get_ticket_draft("TKT-1", default="fallback", state=state), "fallback")
        self.assertEqual(get_ticket_draft("TKT-2", state=state), "Reply two")


class TestSLABadgeHelpers(unittest.TestCase):
    def test_countdown_and_frozen_states(self):
        now = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
        due_future = (now + timedelta(hours=3, minutes=15)).isoformat()
        due_past = (now - timedelta(minutes=42)).isoformat()

        self.assertEqual(
            format_sla_countdown(due_future, sla_status="ON_TRACK", status="OPEN", now=now),
            "3h 15m remaining",
        )
        self.assertEqual(
            format_sla_countdown(due_past, sla_status="BREACHED", status="IN_PROGRESS", now=now),
            "Overdue by 42m",
        )
        self.assertEqual(
            format_sla_countdown(
                due_future,
                sla_status="MET",
                status="RESOLVED",
                resolved_at=now,
                now=now,
            ),
            "SLA Met (Frozen)",
        )
        self.assertEqual(
            format_sla_countdown(
                due_past,
                sla_status="BREACHED",
                status="CLOSED",
                resolved_at=now,
                now=now,
            ),
            "SLA Breached (Frozen)",
        )
        self.assertEqual(
            format_sla_countdown(None, sla_status="ON_TRACK", status="OPEN", now=now),
            "No SLA deadline",
        )

    def test_badges_and_html_rendering(self):
        now = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
        badge_text = format_sla_badge_text(
            "APPROACHING_DEADLINE",
            (now + timedelta(minutes=20)).isoformat(),
            status="OPEN",
            now=now,
        )
        self.assertIn("Approaching SLA", badge_text)
        self.assertIn("20m remaining", badge_text)

        alias_text = format_sla_badge_text(
            "APPROACHING",
            (now + timedelta(minutes=20)).isoformat(),
            status="OPEN",
            now=now,
        )
        self.assertIn("Approaching SLA", alias_text)

        badge_html = render_sla_badge_html("MET", None, status="RESOLVED", now=now)
        self.assertIn("SLA Met (Frozen)", badge_html)
        self.assertIn("<span", badge_html)

        self.assertIn("Critical", format_priority_badge_text("CRITICAL"))
        self.assertEqual(
            format_human_review_badge(True, 0.58),
            "⚠️ Human Review Required (58%)",
        )
        self.assertEqual(
            format_human_review_badge(False, 0.91),
            "✅ Auto-Triaged (91%)",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
