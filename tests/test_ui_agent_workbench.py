"""AppTest and ADR 0006 isolation tests for Agent Workbench UI (Phase 7 Step 7.4.2)."""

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
from src.ui.state import sign_out_staff

_WORKBENCH_HARNESS = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
from src.ui.components.agent_workbench import render_agent_workbench_view
render_agent_workbench_view()
"""


class TestAgentWorkbenchQueueAndDetail(unittest.TestCase):
    @staticmethod
    def _all_rendered_text(at: AppTest) -> str:
        chunks: list[str] = []
        for group in (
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

    def _sample_items(self) -> list[dict]:
        return [
            {
                "id": 1,
                "ticket_number": "CS-10001",
                "customer_id": 10,
                "customer": {"id": 10, "name": "Ravi", "email": "ravi@example.com", "phone": None},
                "subject": "Resolved refund question",
                "description": "Refund completed",
                "channel": "WEB",
                "predicted_category": "REFUND",
                "predicted_priority": "LOW",
                "priority": "LOW",
                "priority_override": None,
                "department": "PAYMENTS",
                "category_confidence": 0.90,
                "priority_confidence": 0.85,
                "requires_human_review": False,
                "status": "RESOLVED",
                "assigned_to": "AGENT",
                "sla_status": "ON_TRACK",
                "response_sla_status": "ON_TRACK",
                "response_sla_breached": False,
                "response_elapsed_ratio": 0.2,
                "response_remaining_minutes": 100.0,
                "response_sla_frozen": True,
                "resolution_sla_status": "ON_TRACK",
                "resolution_sla_breached": False,
                "resolution_elapsed_ratio": 0.3,
                "resolution_remaining_minutes": 200.0,
                "resolution_sla_frozen": True,
                "sla_response_deadline": "2026-12-09T12:00:00+00:00",
                "sla_resolution_deadline": "2026-12-10T12:00:00+00:00",
                "first_responded_at": "2026-12-09T01:00:00+00:00",
                "resolved_at": "2026-12-09T02:00:00+00:00",
                "created_at": "2026-12-09T00:00:00+00:00",
                "updated_at": "2026-12-09T02:00:00+00:00",
            },
            {
                "id": 2,
                "ticket_number": "CS-10002",
                "customer_id": 11,
                "customer": {"id": 11, "name": "Priya", "email": "priya@example.com", "phone": "+91-9000"},
                "subject": "Urgent payment gateway failure",
                "description": "Card declined with debit",
                "channel": "CHAT",
                "predicted_category": "PAYMENT",
                "predicted_priority": "CRITICAL",
                "priority": "CRITICAL",
                "priority_override": None,
                "department": "PAYMENTS",
                "category_confidence": 0.58,
                "priority_confidence": 0.91,
                "requires_human_review": True,
                "inference_latency_ms": 6.4,
                "status": "ESCALATED",
                "assigned_to": "Supervisor_One",
                "sla_status": "BREACHED",
                "response_sla_status": "ON_TRACK",
                "response_sla_breached": False,
                "response_elapsed_ratio": 0.4,
                "response_remaining_minutes": 36.0,
                "response_sla_frozen": True,
                "resolution_sla_status": "BREACHED",
                "resolution_sla_breached": True,
                "resolution_elapsed_ratio": 1.25,
                "resolution_remaining_minutes": -60.0,
                "resolution_sla_frozen": False,
                "sla_response_deadline": "2026-12-09T01:00:00+00:00",
                "sla_resolution_deadline": "2026-12-09T04:00:00+00:00",
                "first_responded_at": "2026-12-09T00:25:00+00:00",
                "resolved_at": None,
                "created_at": "2026-12-09T00:00:00+00:00",
                "updated_at": "2026-12-09T03:00:00+00:00",
            },
        ]

    def _build_factory(self, state_box: dict):
        items = self._sample_items()
        details_by_ticket = {
            "CS-10001": {
                **items[0],
                "messages": [
                    {
                        "id": 10,
                        "sender_type": "CUSTOMER",
                        "message_body": "Refund question",
                        "created_at": "2026-12-09T00:00:00+00:00",
                    }
                ],
                "events": [
                    {
                        "id": 10,
                        "event_type": "TICKET_RESOLVED",
                        "old_value": "IN_PROGRESS",
                        "new_value": "RESOLVED",
                        "triggered_by": "AGENT",
                        "notes": "Resolved cleanly",
                        "created_at": "2026-12-09T02:00:00+00:00",
                    }
                ],
            },
            "CS-10002": {
                **items[1],
                "messages": [
                    {
                        "id": 1,
                        "sender_type": "CUSTOMER",
                        "message_body": "My card was debited twice.",
                        "created_at": "2026-12-09T00:00:00+00:00",
                    },
                    {
                        "id": 2,
                        "sender_type": "AGENT",
                        "message_body": "Checking settlement logs.",
                        "created_at": "2026-12-09T00:25:00+00:00",
                    },
                ],
                "events": [
                    {
                        "id": 1,
                        "event_type": "TICKET_CREATED",
                        "old_value": None,
                        "new_value": "OPEN",
                        "triggered_by": "CUSTOMER",
                        "notes": "ML triage completed.",
                        "created_at": "2026-12-09T00:00:00+00:00",
                    },
                    {
                        "id": 2,
                        "event_type": "ESCALATED",
                        "old_value": "IN_PROGRESS",
                        "new_value": "ESCALATED",
                        "triggered_by": "AGENT",
                        "notes": "Urgent escalation",
                        "created_at": "2026-12-09T01:30:00+00:00",
                    },
                ],
            },
        }

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            params = dict(request.url.params)
            headers = {k.lower(): v for k, v in request.headers.items()}
            body = json.loads(request.content.decode("utf-8")) if request.content else None
            state_box["calls"].append(
                {
                    "method": request.method,
                    "path": path,
                    "params": params,
                    "headers": headers,
                    "body": body,
                }
            )

            if headers.get("x-api-key") != "staff-valid-key":
                return httpx.Response(401, json={"detail": "Unauthorized"})
            if state_box.get("raise_connect_error"):
                raise httpx.ConnectError("offline", request=request)
            if state_box.get("force_500"):
                return httpx.Response(500, json={"detail": "Backend error"})

            if path == "/api/v1/tickets":
                if state_box.get("empty_queue"):
                    return httpx.Response(200, json={"total": 0, "limit": 25, "offset": 0, "items": []})
                total = state_box.get("override_total", len(items))
                offset = int(params.get("offset", 0))
                page_items = [] if offset >= len(items) else items
                return httpx.Response(
                    200,
                    json={
                        "total": total,
                        "limit": int(params.get("limit", 25)),
                        "offset": offset,
                        "items": page_items,
                    },
                )

            if path.startswith("/api/v1/tickets/") and path.endswith("/summarize") and request.method == "POST":
                if state_box.get("summarize_500"):
                    return httpx.Response(500, json={"detail": "Summarization endpoint failure"})
                t_num = path.split("/")[-2]
                force_regen = bool((body or {}).get("force_regenerate", False))
                count = state_box.get("summarize_count", 0) + 1
                state_box["summarize_count"] = count
                if force_regen:
                    return httpx.Response(
                        200,
                        json={
                            "ticket_number": t_num,
                            "summary": f"Regenerated issue summary #{count}. Gateway retry verification required.",
                            "urgency_banner": "BREACHED: Resolution SLA exceeded — prioritize immediately.",
                            "suggested_action": "Verify gateway refund batch and update customer immediately.",
                            "suggested_reply": f"Hello Priya, our payments team has prioritized your duplicate debit review (draft v{count}).",
                            "source": "llm",
                            "sla_target_hours": 4,
                            "sla_deadline": "2026-12-09T04:00:00+00:00",
                            "model_used": "gpt-4o-mini",
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "ticket_number": t_num,
                        "summary": "Cached two-sentence summary. Customer card was debited twice.",
                        "urgency_banner": "BREACHED: Resolution SLA exceeded — Human review required.",
                        "suggested_action": "Inspect payment gateway transaction logs and reconcile duplicate charge.",
                        "suggested_reply": "Hello Priya, we are inspecting your payment transaction logs right now.",
                        "source": "cached",
                        "sla_target_hours": 4,
                        "sla_deadline": "2026-12-09T04:00:00+00:00",
                        "model_used": "cached-draft",
                    },
                )

            if path.startswith("/api/v1/tickets/") and path.endswith("/reply") and request.method == "POST":
                err_code = state_box.get("reply_status_error")
                if err_code:
                    return httpx.Response(int(err_code), json={"detail": f"Reply failed with {err_code}"})
                t_num = path.split("/")[-2]
                detail_obj = details_by_ticket.get(t_num)
                if detail_obj is None:
                    return httpx.Response(404, json={"detail": "Ticket not found."})
                msg_text = str((body or {}).get("message_body") or "")
                detail_obj["status"] = "IN_PROGRESS"
                detail_obj["assigned_to"] = "AGENT"
                detail_obj["response_sla_frozen"] = True
                detail_obj["response_sla_status"] = "ON_TRACK"
                detail_obj["first_responded_at"] = "2026-12-09T03:15:00+00:00"
                detail_obj["messages"].append(
                    {
                        "id": len(detail_obj["messages"]) + 1,
                        "sender_type": "AGENT",
                        "message_body": msg_text,
                        "created_at": "2026-12-09T03:15:00+00:00",
                    }
                )
                detail_obj["events"].append(
                    {
                        "id": len(detail_obj["events"]) + 1,
                        "event_type": "AGENT_REPLY",
                        "old_value": "ESCALATED",
                        "new_value": "IN_PROGRESS",
                        "triggered_by": "AGENT",
                        "notes": "Follow-up agent reply recorded.",
                        "created_at": "2026-12-09T03:15:00+00:00",
                    }
                )
                # Keep queue summary synchronized too
                for row in items:
                    if row["ticket_number"] == t_num:
                        row["status"] = "IN_PROGRESS"
                        row["assigned_to"] = "AGENT"
                        row["response_sla_frozen"] = True
                return httpx.Response(200, json=detail_obj)

            if path.startswith("/api/v1/tickets/") and path.endswith("/assign") and request.method == "POST":
                if state_box.get("lifecycle_connect_error"):
                    raise httpx.ConnectError("network down", request=request)
                err_code = state_box.get("supervisor_status_error") or state_box.get("lifecycle_status_error")
                if err_code:
                    return httpx.Response(int(err_code), json={"detail": state_box.get("error_detail") or f"Assign failed with {err_code}"})
                t_num = path.split("/")[-2]
                detail_obj = details_by_ticket.get(t_num)
                if detail_obj is None:
                    return httpx.Response(404, json={"detail": "Ticket not found."})
                old_assignee = detail_obj.get("assigned_to")
                new_agent = str((body or {}).get("agent_name") or "").strip()
                old_status = detail_obj["status"]
                new_status = "ASSIGNED" if old_status == "OPEN" else old_status
                detail_obj["assigned_to"] = new_agent
                detail_obj["status"] = new_status
                detail_obj["events"].append(
                    {
                        "id": len(detail_obj["events"]) + 1,
                        "event_type": "TICKET_ASSIGNED",
                        "old_value": old_assignee,
                        "new_value": new_agent,
                        "triggered_by": "SUPERVISOR",
                        "notes": str((body or {}).get("notes") or f"Assigned to {new_agent}."),
                        "created_at": "2026-12-09T03:18:00+00:00",
                    }
                )
                for row in items:
                    if row["ticket_number"] == t_num:
                        row["assigned_to"] = new_agent
                        row["status"] = new_status
                return httpx.Response(200, json=detail_obj)

            if path.startswith("/api/v1/tickets/") and path.endswith("/priority") and request.method == "PATCH":
                if state_box.get("lifecycle_connect_error"):
                    raise httpx.ConnectError("network down", request=request)
                err_code = state_box.get("supervisor_status_error") or state_box.get("lifecycle_status_error")
                if err_code:
                    return httpx.Response(
                        int(err_code),
                        json={"detail": state_box.get("error_detail") or f"Priority override failed with {err_code}"},
                    )
                t_num = path.split("/")[-2]
                detail_obj = details_by_ticket.get(t_num)
                if detail_obj is None:
                    return httpx.Response(404, json={"detail": "Ticket not found."})
                old_prio = detail_obj["priority"]
                new_prio = str((body or {}).get("new_priority") or old_prio).upper()
                detail_obj["priority"] = new_prio
                detail_obj["priority_override"] = new_prio
                detail_obj["events"].append(
                    {
                        "id": len(detail_obj["events"]) + 1,
                        "event_type": "PRIORITY_OVERRIDE",
                        "old_value": old_prio,
                        "new_value": new_prio,
                        "triggered_by": "SUPERVISOR",
                        "notes": str((body or {}).get("reason") or f"Overridden to {new_prio}."),
                        "created_at": "2026-12-09T03:19:00+00:00",
                    }
                )
                for row in items:
                    if row["ticket_number"] == t_num:
                        row["priority"] = new_prio
                        row["priority_override"] = new_prio
                return httpx.Response(200, json=detail_obj)

            if path.startswith("/api/v1/tickets/") and path.endswith("/escalate") and request.method == "POST":
                if state_box.get("lifecycle_connect_error"):
                    raise httpx.ConnectError("network down", request=request)
                err_code = state_box.get("lifecycle_status_error") or state_box.get("supervisor_status_error")
                if err_code:
                    return httpx.Response(
                        int(err_code),
                        json={"detail": state_box.get("error_detail") or f"Escalate failed with {err_code}"},
                    )
                t_num = path.split("/")[-2]
                detail_obj = details_by_ticket.get(t_num)
                if detail_obj is None:
                    return httpx.Response(404, json={"detail": "Ticket not found."})
                old_status = detail_obj["status"]
                old_prio = detail_obj["priority"]
                new_prio = (body or {}).get("new_priority")
                detail_obj["status"] = "ESCALATED"
                detail_obj["events"].append(
                    {
                        "id": len(detail_obj["events"]) + 1,
                        "event_type": "ESCALATED",
                        "old_value": old_status,
                        "new_value": "ESCALATED",
                        "triggered_by": "SUPERVISOR" if new_prio else "AGENT",
                        "notes": str((body or {}).get("reason") or ""),
                        "created_at": "2026-12-09T03:20:00+00:00",
                    }
                )
                if new_prio and new_prio != old_prio:
                    detail_obj["priority"] = new_prio
                    detail_obj["priority_override"] = new_prio
                    detail_obj["events"].append(
                        {
                            "id": len(detail_obj["events"]) + 1,
                            "event_type": "PRIORITY_OVERRIDE",
                            "old_value": old_prio,
                            "new_value": new_prio,
                            "triggered_by": "SUPERVISOR",
                            "notes": f"Priority updated during escalation: {(body or {}).get('reason', '')}",
                            "created_at": "2026-12-09T03:20:00+00:00",
                        }
                    )
                for row in items:
                    if row["ticket_number"] == t_num:
                        row["status"] = "ESCALATED"
                        if new_prio and new_prio != old_prio:
                            row["priority"] = new_prio
                            row["priority_override"] = new_prio
                return httpx.Response(200, json=detail_obj)

            if path.startswith("/api/v1/tickets/") and path.endswith("/resolve") and request.method == "POST":
                if state_box.get("lifecycle_connect_error"):
                    raise httpx.ConnectError("network down", request=request)
                err_code = state_box.get("lifecycle_status_error")
                if err_code:
                    return httpx.Response(int(err_code), json={"detail": f"Resolve failed with {err_code}"})
                t_num = path.split("/")[-2]
                detail_obj = details_by_ticket.get(t_num)
                if detail_obj is None:
                    return httpx.Response(404, json={"detail": "Ticket not found."})
                old_status = detail_obj["status"]
                detail_obj["status"] = "RESOLVED"
                detail_obj["resolved_at"] = "2026-12-09T03:30:00+00:00"
                detail_obj["resolution_sla_frozen"] = True
                detail_obj["resolution_sla_status"] = "BREACHED"
                detail_obj["events"].append(
                    {
                        "id": len(detail_obj["events"]) + 1,
                        "event_type": "RESOLVED",
                        "old_value": old_status,
                        "new_value": "RESOLVED",
                        "triggered_by": "SUPERVISOR",
                        "notes": str((body or {}).get("resolution_note") or "Resolved ticket."),
                        "created_at": "2026-12-09T03:30:00+00:00",
                    }
                )
                for row in items:
                    if row["ticket_number"] == t_num:
                        row["status"] = "RESOLVED"
                        row["resolved_at"] = "2026-12-09T03:30:00+00:00"
                        row["resolution_sla_frozen"] = True
                return httpx.Response(200, json=detail_obj)

            if path.startswith("/api/v1/tickets/") and path.endswith("/close") and request.method == "POST":
                err_code = state_box.get("lifecycle_status_error")
                if err_code:
                    return httpx.Response(int(err_code), json={"detail": f"Close failed with {err_code}"})
                t_num = path.split("/")[-2]
                detail_obj = details_by_ticket.get(t_num)
                if detail_obj is None:
                    return httpx.Response(404, json={"detail": "Ticket not found."})
                old_status = detail_obj["status"]
                detail_obj["status"] = "CLOSED"
                detail_obj["events"].append(
                    {
                        "id": len(detail_obj["events"]) + 1,
                        "event_type": "CLOSED",
                        "old_value": old_status,
                        "new_value": "CLOSED",
                        "triggered_by": "AGENT",
                        "notes": str((body or {}).get("notes") or "Ticket confirmed and closed."),
                        "created_at": "2026-12-09T03:40:00+00:00",
                    }
                )
                for row in items:
                    if row["ticket_number"] == t_num:
                        row["status"] = "CLOSED"
                return httpx.Response(200, json=detail_obj)

            if path in {"/api/v1/tickets/CS-10001", "/api/v1/tickets/CS-10002"}:
                t_num = path.split("/")[-1]
                if state_box.get("detail_404") and t_num == "CS-10002":
                    return httpx.Response(404, json={"detail": "Ticket not found."})
                return httpx.Response(200, json=details_by_ticket[t_num])

            return httpx.Response(404, json={"detail": "Not found"})

        transport = httpx.MockTransport(handler)

        def _factory(base_url=None):
            return SupportAPIClient(
                base_url=base_url or "http://127.0.0.1:8000",
                transport=transport,
            )

        return _factory

    def test_unauthenticated_staff_boundary_blocks_data_and_http_calls(self):
        state_box = {"calls": []}
        factory = self._build_factory(state_box)

        with patch("src.ui.components.agent_workbench.get_api_client", side_effect=factory):
            at = AppTest.from_string(_WORKBENCH_HARNESS)
            at.run()

            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(state_box["calls"]), 0)
            rendered = self._all_rendered_text(at)
            self.assertIn("Staff authentication is required", rendered)
            self.assertNotIn("priya@example.com", rendered)

    def test_queue_filters_pagination_live_sla_sorting_disclosure_and_detail_inspector(self):
        state_box = {"calls": [], "override_total": 250}
        factory = self._build_factory(state_box)

        with patch("src.ui.components.agent_workbench.get_api_client", side_effect=factory):
            at = AppTest.from_string(_WORKBENCH_HARNESS)
            at.session_state["ui_is_authenticated"] = True
            at.session_state["ui_api_key"] = "staff-valid-key"
            at.run()

            # 1. Initial load: single GET /api/v1/tickets (no N+1 get_ticket) & 200-ticket disclosure
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(state_box["calls"]), 1)
            first_call = state_box["calls"][0]
            self.assertEqual(first_call["path"], "/api/v1/tickets")
            self.assertEqual(first_call["params"], {"limit": "25", "offset": "0"})
            self.assertEqual(first_call["headers"]["x-api-key"], "staff-valid-key")

            rendered = self._all_rendered_text(at)
            # Active BREACHED CS-10002 rendered before RESOLVED CS-10001
            self.assertLess(rendered.index("CS-10002"), rendered.index("CS-10001"))
            self.assertIn("fetched window", rendered)
            self.assertIn("max 200 per request", rendered)
            self.assertIn("backend total=250", rendered)

            # 2. Pagination advances offset, then changing filter resets offset back to 0
            next_btn = next(b for b in at.button if b.label == "Next Page")
            next_btn.click().run()
            self.assertEqual(state_box["calls"][-1]["params"]["offset"], "25")

            # Set Live SLA Status = BREACHED and Customer ID = 11, then Apply Filters
            at.selectbox[3].set_value("BREACHED")
            at.text_input[0].input("11")
            apply_btn = next(b for b in at.button if b.label == "Apply Filters")
            apply_btn.click().run()

            filter_call = state_box["calls"][-1]
            self.assertEqual(filter_call["params"]["offset"], "0")
            self.assertEqual(filter_call["params"]["customer_id"], "11")
            # Persisted DB sla_status MUST NOT be sent to backend; filtered dynamically on live SLA
            self.assertNotIn("sla_status", filter_call["params"])
            filtered_text = self._all_rendered_text(at)
            self.assertIn("CS-10002", filtered_text)
            self.assertNotIn("CS-10001", filtered_text)

            # 3. Invalid Customer ID ("abc") shows validation error and makes NO extra HTTP call
            calls_before_bad_cid = len(state_box["calls"])
            at.text_input[0].input("abc")
            next(b for b in at.button if b.label == "Apply Filters").click().run()
            self.assertEqual(len(state_box["calls"]), calls_before_bad_cid)
            self.assertIn("Customer ID must be a positive integer", self._all_rendered_text(at))

            # Reset Filters restores clean defaults
            next(b for b in at.button if b.label == "Reset Filters").click().run()
            self.assertEqual(at.session_state["ui_workbench_filters"]["offset"], 0)
            self.assertIsNone(at.session_state["ui_workbench_filters"]["customer_id"])
            self.assertIsNone(at.session_state["ui_workbench_filters"]["sla_status"])

            # 4. Inspect CS-10002 -> calls GET /api/v1/tickets/CS-10002 and renders full detail
            inspect_btns = [b for b in at.button if b.label == "Inspect"]
            # CS-10002 is first due to BREACHED active priority sorting
            inspect_btns[0].click().run()

            detail_calls = [c for c in state_box["calls"] if c["path"] == "/api/v1/tickets/CS-10002"]
            self.assertGreaterEqual(len(detail_calls), 1)
            detail_text = self._all_rendered_text(at)
            self.assertIn("priya@example.com", detail_text)
            self.assertIn("+91-9000", detail_text)
            self.assertIn("58% confidence", detail_text)
            self.assertIn("Human Review Required", detail_text)
            self.assertIn("6.40 ms", detail_text)
            self.assertIn("My card was debited twice.", detail_text)
            self.assertIn("Checking settlement logs.", detail_text)
            self.assertIn("TICKET_CREATED", detail_text)
            self.assertIn("Urgent escalation", detail_text)
            self.assertNotIn("sentiment", detail_text.lower())

            # 5. Stale / deleted 404 clears ui_selected_ticket and ui_selected_ticket_detail safely
            state_box["detail_404"] = True
            next(b for b in at.button if b.label == "Refresh Detail").click().run()
            self.assertIsNone(at.session_state["ui_selected_ticket"])
            self.assertIsNone(at.session_state["ui_selected_ticket_detail"])
            self.assertIn("not found", self._all_rendered_text(at))

    def test_empty_queue_and_backend_errors_handled_gracefully(self):
        state_box = {"calls": [], "empty_queue": True}
        factory = self._build_factory(state_box)

        with patch("src.ui.components.agent_workbench.get_api_client", side_effect=factory):
            at = AppTest.from_string(_WORKBENCH_HARNESS)
            at.session_state["ui_is_authenticated"] = True
            at.session_state["ui_api_key"] = "staff-valid-key"
            at.run()
            self.assertIn("No tickets match the current queue filters", self._all_rendered_text(at))

            state_box["empty_queue"] = False
            state_box["force_500"] = True
            at.run()
            self.assertIn("Unable to load ticket queue", self._all_rendered_text(at))

    def test_adr0006_agent_workbench_import_isolation(self):
        script = "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {str(ROOT)!r})",
                "import src.ui.components.agent_workbench",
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
                "assert not leaks, f'Agent workbench isolation violated: {leaks}'",
                "print('AGENT_WORKBENCH_ISOLATION_OK')",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("AGENT_WORKBENCH_ISOLATION_OK", proc.stdout)

    def test_hitl_llm_summarize_draft_protection_and_approved_reply_workflow(self):
        state_box = {"calls": []}
        factory = self._build_factory(state_box)

        with patch("src.ui.components.agent_workbench.get_api_client", side_effect=factory):
            at = AppTest.from_string(_WORKBENCH_HARNESS)
            at.session_state["ui_is_authenticated"] = True
            at.session_state["ui_api_key"] = "staff-valid-key"
            at.run()

            # Select active CS-10002 (sorted first)
            next(b for b in at.button if b.label == "Inspect").click().run()
            self.assertEqual(at.session_state["ui_selected_ticket"], "CS-10002")

            # Blank-reply validation rejects empty body before calling API
            calls_before_blank = len(state_box["calls"])
            at.checkbox[0].check().run()
            at.text_area[0].input("   ")
            next(b for b in at.button if b.label == "Send Approved Reply").click().run()
            self.assertIn("Reply message is required.", self._all_rendered_text(at))
            self.assertEqual(len([c for c in state_box["calls"][calls_before_blank:] if c["path"].endswith("/reply")]), 0)
            at.checkbox[0].uncheck().run()

            # Send Approved Reply must start disabled until explicit human approval checkbox is ticked
            send_btn = next(b for b in at.button if b.label == "Send Approved Reply")
            self.assertTrue(send_btn.disabled)

            # In-flight locks disable both AI summarize and reply submission buttons cleanly
            at.session_state["_workbench_llm_inflight"] = {"CS-10002": True}
            at.session_state["_workbench_reply_inflight"] = {"CS-10002": True}
            at.run()
            self.assertTrue(next(b for b in at.button if b.label == "Generate AI Summary").disabled)
            self.assertTrue(next(b for b in at.button if b.label == "Regenerate Summary").disabled)
            self.assertTrue(next(b for b in at.button if b.label == "Send Approved Reply").disabled)
            at.session_state["_workbench_llm_inflight"] = {}
            at.session_state["_workbench_reply_inflight"] = {}
            at.run()

            # 1. Click Generate AI Summary -> force_regenerate=False; NEVER auto-sends reply
            next(b for b in at.button if b.label == "Generate AI Summary").click().run()
            llm_calls = [c for c in state_box["calls"] if c["path"].endswith("/summarize")]
            reply_calls = [c for c in state_box["calls"] if c["path"].endswith("/reply")]
            self.assertEqual(len(llm_calls), 1)
            self.assertEqual(llm_calls[0]["body"], {"force_regenerate": False})
            self.assertEqual(len(reply_calls), 0)

            rendered = self._all_rendered_text(at)
            self.assertIn("BREACHED: Resolution SLA exceeded", rendered)
            self.assertIn("Cached two-sentence summary.", rendered)
            self.assertIn("Inspect payment gateway transaction logs", rendered)
            self.assertIn("Cached Draft", rendered)
            self.assertIn("cached-draft", rendered)
            self.assertIn("4h", rendered)

            # Empty draft was cleanly populated with AI suggestion; Send Reply still requires approval
            expected_v1 = "Hello Priya, we are inspecting your payment transaction logs right now."
            self.assertEqual(at.text_area[0].value, expected_v1)
            self.assertEqual(at.session_state["ui_llm_drafts"]["CS-10002"], expected_v1)
            self.assertTrue(next(b for b in at.button if b.label == "Send Approved Reply").disabled)

            # 2. Manually edit draft, then click Regenerate Summary (force_regenerate=True)
            manual_draft = "Hello Priya, I checked batch #882 and reversed the duplicate charge manually."
            at.text_area[0].input(manual_draft)
            next(b for b in at.button if b.label == "Regenerate Summary").click().run()

            regen_calls = [c for c in state_box["calls"] if c["path"].endswith("/summarize")]
            self.assertEqual(len(regen_calls), 2)
            self.assertEqual(regen_calls[-1]["body"], {"force_regenerate": True})

            # Manual draft MUST be preserved and confirmation buttons must appear
            self.assertEqual(at.text_area[0].value, manual_draft)
            self.assertEqual(at.session_state["ui_llm_drafts"]["CS-10002"], manual_draft)
            confirm_text = self._all_rendered_text(at)
            self.assertIn("Unsent manual draft edits detected", confirm_text)
            self.assertIn("Live LLM Draft", confirm_text)
            self.assertIn("gpt-4o-mini", confirm_text)

            # Keep My Manual Draft dismisses confirmation without overwriting manual text
            next(b for b in at.button if b.label == "Keep My Manual Draft").click().run()
            self.assertEqual(at.text_area[0].value, manual_draft)
            self.assertEqual(at.session_state["ui_llm_drafts"]["CS-10002"], manual_draft)
            self.assertFalse(any(b.label == "Replace Draft with AI Suggestion" for b in at.button))

            # Regenerate again and explicitly confirm Replace Draft with AI Suggestion
            next(b for b in at.button if b.label == "Regenerate Summary").click().run()
            next(b for b in at.button if b.label == "Replace Draft with AI Suggestion").click().run()
            self.assertIn("draft v3", at.text_area[0].value)
            expected_v3 = at.text_area[0].value

            # 3. Summarize API failure preserves current edited draft intact
            state_box["summarize_500"] = True
            next(b for b in at.button if b.label == "Regenerate Summary").click().run()
            self.assertIn("Unable to summarize ticket CS-10002", self._all_rendered_text(at))
            self.assertEqual(at.text_area[0].value, expected_v3)
            self.assertEqual(at.session_state["ui_llm_drafts"]["CS-10002"], expected_v3)
            state_box["summarize_500"] = False

            # 4. Reply API failure preserves approved draft intact and does NOT clear ui_llm_drafts
            state_box["reply_status_error"] = 500
            at.checkbox[0].check().run()
            self.assertFalse(next(b for b in at.button if b.label == "Send Approved Reply").disabled)
            next(b for b in at.button if b.label == "Send Approved Reply").click().run()
            self.assertIn("Unable to send reply to CS-10002", self._all_rendered_text(at))
            self.assertEqual(at.text_area[0].value, expected_v3)
            self.assertEqual(at.session_state["ui_llm_drafts"]["CS-10002"], expected_v3)
            state_box["reply_status_error"] = None

            # 5. Human-approved Send Reply succeeds, clears draft, refreshes detail & conversation
            at.checkbox[0].check().run()
            next(b for b in at.button if b.label == "Send Approved Reply").click().run()
            reply_calls = [c for c in state_box["calls"] if c["path"].endswith("/reply")]
            self.assertEqual(len(reply_calls), 2)  # failed 500 attempt + succeeded 200 attempt
            self.assertEqual(reply_calls[-1]["body"], {"message_body": expected_v3})
            self.assertNotIn("CS-10002", at.session_state["ui_llm_drafts"])
            self.assertEqual(at.text_area[0].value, "")
            self.assertFalse(at.checkbox[0].value)

            after_reply_text = self._all_rendered_text(at)
            self.assertIn("Reply sent for **CS-10002**", after_reply_text)
            self.assertIn("IN_PROGRESS", after_reply_text)
            self.assertIn(expected_v3, after_reply_text)
            self.assertIn("AGENT_REPLY", after_reply_text)

    def test_resolved_ticket_disables_reply_and_signout_clears_hitl_state(self):
        state_box = {"calls": []}
        factory = self._build_factory(state_box)

        with patch("src.ui.components.agent_workbench.get_api_client", side_effect=factory):
            at = AppTest.from_string(_WORKBENCH_HARNESS)
            at.session_state["ui_is_authenticated"] = True
            at.session_state["ui_api_key"] = "staff-valid-key"
            at.run()

            # Select RESOLVED CS-10001 (second Inspect button)
            inspect_btns = [b for b in at.button if b.label == "Inspect"]
            inspect_btns[1].click().run()
            self.assertEqual(at.session_state["ui_selected_ticket"], "CS-10001")

            # Summarize works for RESOLVED tickets while reply controls stay disabled
            self.assertFalse(next(b for b in at.button if b.label == "Generate AI Summary").disabled)
            self.assertTrue(at.checkbox[0].disabled)
            self.assertTrue(next(b for b in at.button if b.label == "Send Approved Reply").disabled)
            self.assertIn("Replies are disabled while ticket status is **RESOLVED**", self._all_rendered_text(at))

            next(b for b in at.button if b.label == "Generate AI Summary").click().run()
            self.assertIn("CS-10001", at.session_state["_workbench_llm_results"])
            self.assertIn("CS-10001", at.session_state["ui_llm_drafts"])

            # Sign out clears drafts and all _workbench_* / workbench_reply_* transient state
            snapshot = dict(at.session_state._state.filtered_state)
            cleaned = sign_out_staff(snapshot)
            self.assertEqual(cleaned["ui_llm_drafts"], {})
            self.assertIsNone(cleaned["ui_selected_ticket"])
            self.assertFalse(
                any(
                    isinstance(k, str)
                    and (
                        k.startswith("_workbench_")
                        or k.startswith("workbench_reply_")
                        or k.startswith("workbench_lifecycle_")
                    )
                    for k in cleaned.keys()
                )
            )

    def test_staff_lifecycle_escalate_resolve_close_validation_errors_receipts_and_refresh(self):
        state_box = {"calls": []}
        factory = self._build_factory(state_box)

        def _ta_by_label(app: AppTest, prefix: str):
            return next(t for t in app.text_area if t.label.startswith(prefix))

        def _cb_by_label(app: AppTest, prefix: str):
            return next(c for c in app.checkbox if c.label.startswith(prefix))

        with patch("src.ui.components.agent_workbench.get_api_client", side_effect=factory):
            at = AppTest.from_string(_WORKBENCH_HARNESS)
            at.session_state["ui_is_authenticated"] = True
            at.session_state["ui_role"] = "AGENT"
            at.session_state["ui_api_key"] = "staff-valid-key"
            at.run()

            # Select active ESCALATED CS-10002 (verifies re-escalation support too)
            next(b for b in at.button if b.label == "Inspect").click().run()
            self.assertEqual(at.session_state["ui_selected_ticket"], "CS-10002")

            # Scope guard: Supervisor Assign / Priority Override forms do NOT exist in Step 7.4.4.2
            self.assertFalse(any(b.label in {"Assign Ticket", "Apply Priority Override"} for b in at.button))

            # Initial gating: confirmation checkboxes required; Close disabled on ESCALATED
            self.assertTrue(next(b for b in at.button if b.label == "Escalate Ticket").disabled)
            self.assertTrue(next(b for b in at.button if b.label == "Resolve Ticket").disabled)
            self.assertTrue(next(b for b in at.button if b.label == "Close Ticket").disabled)
            self.assertTrue(_cb_by_label(at, "I confirm closing").disabled)

            # 1. Escalate blank validation makes 0 API calls
            calls_before = len(state_box["calls"])
            _cb_by_label(at, "I confirm escalating").check().run()
            _ta_by_label(at, "Escalation Reason").input("   ")
            next(b for b in at.button if b.label == "Escalate Ticket").click().run()
            self.assertIn("Escalation reason is required.", self._all_rendered_text(at))
            self.assertEqual(len([c for c in state_box["calls"][calls_before:] if c["path"].endswith("/escalate")]), 0)

            # 2. Error handling (401/403/404/409/422 & ConnectError) preserves Escalate input intact
            preserved_reason = "Needs urgent tier-2 gateway reconciliation"
            _ta_by_label(at, "Escalation Reason").input(preserved_reason).run()
            for err_code, expected_msg in (
                (403, "Access denied (403)"),
                (404, "Ticket not found (404)"),
                (409, "Action not permitted in current ticket state (409)"),
                (422, "Invalid request parameters (422)"),
            ):
                state_box["lifecycle_status_error"] = err_code
                _cb_by_label(at, "I confirm escalating").check().run()
                next(b for b in at.button if b.label == "Escalate Ticket").click().run()
                self.assertIn(expected_msg, self._all_rendered_text(at))
                self.assertEqual(_ta_by_label(at, "Escalation Reason").value, preserved_reason)
            state_box["lifecycle_status_error"] = None

            state_box["lifecycle_connect_error"] = True
            next(b for b in at.button if b.label == "Escalate Ticket").click().run()
            self.assertIn("Backend connection error", self._all_rendered_text(at))
            self.assertEqual(_ta_by_label(at, "Escalation Reason").value, preserved_reason)
            state_box["lifecycle_connect_error"] = False

            # Duplicate in-flight lock disables Escalate / Resolve / Close buttons safely
            at.session_state["_workbench_lifecycle_inflight"] = {
                "CS-10002:escalate": True,
                "CS-10002:resolve": True,
                "CS-10002:close": True,
            }
            at.run()
            self.assertTrue(next(b for b in at.button if b.label == "Escalate Ticket").disabled)
            self.assertTrue(next(b for b in at.button if b.label == "Resolve Ticket").disabled)
            at.session_state["_workbench_lifecycle_inflight"] = {}
            at.run()

            # 3. Successful Agent Escalate omits new_priority, clears inputs, prints receipt & refreshes audit
            _ta_by_label(at, "Escalation Reason").input(preserved_reason)
            _cb_by_label(at, "I confirm escalating").check().run()
            next(b for b in at.button if b.label == "Escalate Ticket").click().run()
            esc_calls = [c for c in state_box["calls"] if c["path"].endswith("/escalate")]
            self.assertEqual(esc_calls[-1]["body"], {"reason": preserved_reason})
            self.assertNotIn("new_priority", esc_calls[-1]["body"])
            self.assertEqual(_ta_by_label(at, "Escalation Reason").value, "")
            self.assertFalse(_cb_by_label(at, "I confirm escalating").value)
            after_esc = self._all_rendered_text(at)
            self.assertIn("Escalate Ticket succeeded for **CS-10002**", after_esc)
            self.assertIn(preserved_reason, after_esc)

            # 4. Switch to Supervisor view & Resolve with optional blank note -> {} payload, Resolution SLA frozen
            at.session_state["ui_role"] = "SUPERVISOR"
            at.run()
            _ta_by_label(at, "Resolution Note").input("   ")
            _cb_by_label(at, "I confirm this ticket is resolved").check().run()
            next(b for b in at.button if b.label == "Resolve Ticket").click().run()
            res_calls = [c for c in state_box["calls"] if c["path"].endswith("/resolve")]
            self.assertEqual(res_calls[-1]["body"], {})
            self.assertEqual(_ta_by_label(at, "Resolution Note").value, "")
            after_res = self._all_rendered_text(at)
            self.assertIn("Resolve Ticket succeeded for **CS-10002**", after_res)
            self.assertIn("Status: **RESOLVED**", after_res)
            self.assertIn("Resolution SLA: BREACHED (Frozen: Yes)", after_res)
            # Now Escalate/Resolve disabled while Close becomes enabled
            self.assertTrue(_cb_by_label(at, "I confirm escalating").disabled)
            self.assertTrue(_cb_by_label(at, "I confirm this ticket is resolved").disabled)
            self.assertFalse(_cb_by_label(at, "I confirm closing").disabled)

            # 5. Close from RESOLVED with optional notes -> CLOSED locks all lifecycle forms
            _ta_by_label(at, "Closing Notes").input("Confirmed with customer.")
            _cb_by_label(at, "I confirm closing").check().run()
            next(b for b in at.button if b.label == "Close Ticket").click().run()
            cls_calls = [c for c in state_box["calls"] if c["path"].endswith("/close")]
            self.assertEqual(cls_calls[-1]["body"], {"notes": "Confirmed with customer."})
            self.assertEqual(_ta_by_label(at, "Closing Notes").value, "")
            after_cls = self._all_rendered_text(at)
            self.assertIn("Close Ticket succeeded for **CS-10002**", after_cls)
            self.assertIn("Status: **CLOSED**", after_cls)
            self.assertTrue(_cb_by_label(at, "I confirm closing").disabled)
            self.assertTrue(next(b for b in at.button if b.label == "Close Ticket").disabled)

            # Sign out wipes workbench_lifecycle_* and _workbench_lifecycle_* cleanly
            snap = dict(at.session_state._state.filtered_state)
            cleaned = sign_out_staff(snap)
            self.assertFalse(
                any(
                    isinstance(k, str)
                    and (k.startswith("_workbench_") or k.startswith("workbench_lifecycle_"))
                    for k in cleaned.keys()
                )
            )

    def test_supervisor_rbac_assign_priority_override_escalate_priority_and_errors(self):
        state_box = {"calls": []}
        factory = self._build_factory(state_box)

        def _ti_by_label(app: AppTest, prefix: str):
            return next(t for t in app.text_input if t.label.startswith(prefix))

        def _ta_by_label(app: AppTest, prefix: str):
            return next(t for t in app.text_area if t.label.startswith(prefix))

        def _sb_by_label(app: AppTest, prefix: str):
            return next(s for s in app.selectbox if s.label.startswith(prefix))

        def _cb_by_label(app: AppTest, prefix: str):
            return next(c for c in app.checkbox if c.label.startswith(prefix))

        with patch("src.ui.components.agent_workbench.get_api_client", side_effect=factory):
            at = AppTest.from_string(_WORKBENCH_HARNESS)
            at.session_state["ui_is_authenticated"] = True
            at.session_state["ui_role"] = "AGENT"
            at.session_state["ui_api_key"] = "staff-valid-key"
            at.run()

            # 1. Inspect CS-10002 as Agent: Supervisor controls MUST NOT be actionable
            next(b for b in at.button if b.label == "Inspect").click().run()
            self.assertFalse(any(b.label in {"Assign Ticket", "Apply Priority Override"} for b in at.button))
            self.assertFalse(any(s.label.startswith("Optional Priority Change") for s in at.selectbox))
            self.assertIn("require an authenticated Supervisor role", self._all_rendered_text(at))

            # 2. Switch to Supervisor view: Assign, Priority Override, and Escalate priority unlock
            at.session_state["ui_role"] = "SUPERVISOR"
            at.run()
            self.assertTrue(next(b for b in at.button if b.label == "Assign Ticket").disabled)
            self.assertTrue(next(b for b in at.button if b.label == "Apply Priority Override").disabled)
            esc_prio_sb = _sb_by_label(at, "Optional Priority Change (Supervisor Only)")
            self.assertIsNone(esc_prio_sb.value["value"])

            # 3. Assign validation error makes 0 API calls
            calls_before = len(state_box["calls"])
            _cb_by_label(at, "I confirm assigning").check().run()
            _ti_by_label(at, "Assign To Agent").input("   ")
            next(b for b in at.button if b.label == "Assign Ticket").click().run()
            self.assertIn("Agent name is required.", self._all_rendered_text(at))
            self.assertEqual(len([c for c in state_box["calls"][calls_before:] if c["path"].endswith("/assign")]), 0)

            # 4. Authoritative backend 403 Forbidden (e.g. UI role cannot bypass server RBAC) & 401/404/422/ConnectError
            _ti_by_label(at, "Assign To Agent").input("Agent_Priya")
            _ta_by_label(at, "Assignment Notes").input("Urgent routing")
            for err_code, detail, expected in (
                (403, "Role 'AGENT' is not authorized", "Access denied (403)"),
                (401, "Invalid API key", "Authentication required (401)"),
                (404, "Ticket missing", "Ticket not found (404)"),
                (422, "Validation error", "Invalid request parameters (422)"),
            ):
                state_box["supervisor_status_error"] = err_code
                state_box["error_detail"] = detail
                _cb_by_label(at, "I confirm assigning").check().run()
                next(b for b in at.button if b.label == "Assign Ticket").click().run()
                self.assertIn(expected, self._all_rendered_text(at))
                self.assertEqual(_ti_by_label(at, "Assign To Agent").value, "Agent_Priya")
                self.assertEqual(_ta_by_label(at, "Assignment Notes").value, "Urgent routing")
            state_box["supervisor_status_error"] = None
            state_box["error_detail"] = None

            state_box["lifecycle_connect_error"] = True
            next(b for b in at.button if b.label == "Assign Ticket").click().run()
            self.assertIn("Backend connection error", self._all_rendered_text(at))
            self.assertEqual(_ti_by_label(at, "Assign To Agent").value, "Agent_Priya")
            state_box["lifecycle_connect_error"] = False

            # Duplicate in-flight guard disables Supervisor Assign / Override buttons
            at.session_state["_workbench_lifecycle_inflight"] = {
                "CS-10002:assign": True,
                "CS-10002:priority_override": True,
            }
            at.run()
            self.assertTrue(next(b for b in at.button if b.label == "Assign Ticket").disabled)
            self.assertTrue(next(b for b in at.button if b.label == "Apply Priority Override").disabled)
            at.session_state["_workbench_lifecycle_inflight"] = {}
            at.run()

            # 5. Successful Assign clears inputs, shows receipt, refreshes detail & audit trail
            _ti_by_label(at, "Assign To Agent").input("Agent_Priya")
            _ta_by_label(at, "Assignment Notes").input("Urgent routing")
            _cb_by_label(at, "I confirm assigning").check().run()
            next(b for b in at.button if b.label == "Assign Ticket").click().run()
            assign_calls = [c for c in state_box["calls"] if c["path"].endswith("/assign")]
            self.assertEqual(assign_calls[-1]["body"], {"agent_name": "Agent_Priya", "notes": "Urgent routing"})
            self.assertEqual(_ti_by_label(at, "Assign To Agent").value, "")
            self.assertEqual(_ta_by_label(at, "Assignment Notes").value, "")
            after_assign = self._all_rendered_text(at)
            self.assertIn("Assign Ticket succeeded for **CS-10002**", after_assign)
            self.assertIn("Assignee: **Agent_Priya**", after_assign)
            self.assertIn("TICKET_ASSIGNED", after_assign)

            # 6. Option A 409 Conflict on Priority Override preserves backend message & entered inputs
            state_box["supervisor_status_error"] = 409
            state_box["error_detail"] = (
                "Cannot override priority after first response when narrowing the response "
                "deadline would alter the already-frozen Response SLA status or breach history."
            )
            _sb_by_label(at, "New Priority *").set_value("HIGH")
            _ta_by_label(at, "Override Reason").input("Escalated VIP account")
            _cb_by_label(at, "I confirm overriding ticket priority").check().run()
            next(b for b in at.button if b.label == "Apply Priority Override").click().run()
            prio_err_text = self._all_rendered_text(at)
            self.assertIn("Action not permitted in current ticket state (409)", prio_err_text)
            self.assertIn("already-frozen Response SLA", prio_err_text)
            self.assertEqual(_ta_by_label(at, "Override Reason").value, "Escalated VIP account")
            self.assertEqual(_sb_by_label(at, "New Priority *").value, "HIGH")
            state_box["supervisor_status_error"] = None
            state_box["error_detail"] = None

            # 7. Successful Priority Override (PATCH /priority) updates priority, receipt & audit event
            next(b for b in at.button if b.label == "Apply Priority Override").click().run()
            prio_calls = [c for c in state_box["calls"] if c["path"].endswith("/priority")]
            self.assertEqual(prio_calls[-1]["method"], "PATCH")
            self.assertEqual(prio_calls[-1]["body"], {"new_priority": "HIGH", "reason": "Escalated VIP account"})
            self.assertEqual(_ta_by_label(at, "Override Reason").value, "")
            after_prio = self._all_rendered_text(at)
            self.assertIn("Override Priority succeeded for **CS-10002**", after_prio)
            self.assertIn("Priority: **HIGH**", after_prio)
            self.assertIn("PRIORITY_OVERRIDE", after_prio)

            # 8. Escalate in Supervisor mode with default None omits new_priority
            _ta_by_label(at, "Escalation Reason").input("Tier 2 check without priority change")
            _cb_by_label(at, "I confirm escalating").check().run()
            next(b for b in at.button if b.label == "Escalate Ticket").click().run()
            esc_calls = [c for c in state_box["calls"] if c["path"].endswith("/escalate")]
            self.assertEqual(esc_calls[-1]["body"], {"reason": "Tier 2 check without priority change"})
            self.assertNotIn("new_priority", esc_calls[-1]["body"])

            # 9. Escalate in Supervisor mode selecting CRITICAL includes new_priority and resets selectbox to None
            esc_prio_sb = _sb_by_label(at, "Optional Priority Change (Supervisor Only)")
            esc_prio_sb.select("CRITICAL")
            _ta_by_label(at, "Escalation Reason").input("Critical settlement outage")
            _cb_by_label(at, "I confirm escalating").check().run()
            next(b for b in at.button if b.label == "Escalate Ticket").click().run()
            esc_calls = [c for c in state_box["calls"] if c["path"].endswith("/escalate")]
            self.assertEqual(
                esc_calls[-1]["body"],
                {"reason": "Critical settlement outage", "new_priority": "CRITICAL"},
            )
            after_sup_esc = self._all_rendered_text(at)
            self.assertIn("Priority: **CRITICAL**", after_sup_esc)
            self.assertIsNone(_sb_by_label(at, "Optional Priority Change (Supervisor Only)").value["value"])

            # 10. Resolve locks Supervisor Assign / Priority Override cleanly (disabled in RESOLVED)
            _cb_by_label(at, "I confirm this ticket is resolved").check().run()
            next(b for b in at.button if b.label == "Resolve Ticket").click().run()
            self.assertTrue(next(b for b in at.button if b.label == "Assign Ticket").disabled)
            self.assertTrue(next(b for b in at.button if b.label == "Apply Priority Override").disabled)
            self.assertTrue(_sb_by_label(at, "Optional Priority Change (Supervisor Only)").disabled)

    def test_e2e_real_fastapi_full_lifecycle_sla_option_a_rbac_audit_and_signout(self):
        """Step 7.4.4.4 E2E: AppTest UI -> SupportAPIClient -> Real FastAPI + SQLite DB."""
        from datetime import datetime, timedelta, timezone
        import tempfile
        from fastapi.testclient import TestClient
        from sqlalchemy.orm import Session, sessionmaker

        from src.api.dependencies import get_prediction_service_dep
        from src.api.main import create_app
        from src.core.config import Settings
        from src.database.session import Base, create_db_engine, get_db
        from src.services.routing_service import route_ticket
        from src.services.ticket_service import TicketService

        class _LowStubPredictionService:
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
                    "latency_ms": 1.2,
                    **routed,
                }

        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        db_path = Path(tmp_dir.name) / "ui_e2e.db"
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

        agent_key = "e2e-agent-key-1111"
        sup_key = "e2e-supervisor-key-2222"
        stub_pred = _LowStubPredictionService()
        app_settings = Settings(
            _env_file=None,
            DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
            AGENT_API_KEY=agent_key,
            SUPERVISOR_API_KEY=sup_key,
            OPENAI_API_KEY=None,
        )
        app = create_app(app_settings=app_settings)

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

        app.dependency_overrides[get_db] = _override_get_db
        app.dependency_overrides[get_prediction_service_dep] = lambda: stub_pred

        # Seed one OPEN LOW-priority ticket created 2h ago so first reply freezes Response SLA as ON_TRACK
        # while Option A allows LOW->HIGH (4h resp) and rejects HIGH->CRITICAL (1h resp) with real 409.
        with TestSession() as seed_db:
            svc = TicketService(prediction_service=stub_pred)
            created = svc.create_ticket(
                seed_db,
                customer_name="Meera Nair",
                customer_email="meera@example.com",
                subject="Payment reconciliation pending",
                description="Charged twice for order ORD-9001",
                channel="WEB",
                created_at=datetime.now(timezone.utc) - timedelta(hours=2),
                commit=True,
            )
            ticket_num = created["ticket_number"]
            initial_res_deadline = created["sla_resolution_deadline"]

        with patch("src.api.main.get_prediction_service", return_value=stub_pred), patch(
            "src.api.main.check_db_connection", return_value=True
        ):
            fastapi_client = TestClient(app)
            self.addCleanup(fastapi_client.close)

            recorded_calls: list[dict] = []

            def _bridge_handler(request: httpx.Request) -> httpx.Response:
                resp = fastapi_client.request(
                    method=request.method,
                    url=request.url.raw_path.decode("ascii"),
                    headers=dict(request.headers),
                    content=request.content,
                )
                recorded_calls.append(
                    {
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": resp.status_code,
                        "body": json.loads(request.content.decode("utf-8")) if request.content else None,
                    }
                )
                return httpx.Response(
                    status_code=resp.status_code,
                    headers=dict(resp.headers),
                    content=resp.content,
                )

            bridge_transport = httpx.MockTransport(_bridge_handler)

            def _e2e_factory(base_url=None):
                return SupportAPIClient(
                    base_url=base_url or "http://127.0.0.1:8000",
                    transport=bridge_transport,
                )

            def _ti_by_label(app_inst: AppTest, prefix: str):
                return next(t for t in app_inst.text_input if t.label.startswith(prefix))

            def _ta_by_label(app_inst: AppTest, prefix: str):
                return next(t for t in app_inst.text_area if t.label.startswith(prefix))

            def _sb_by_label(app_inst: AppTest, prefix: str):
                return next(s for s in app_inst.selectbox if s.label.startswith(prefix))

            def _cb_by_label(app_inst: AppTest, prefix: str):
                return next(c for c in app_inst.checkbox if c.label.startswith(prefix))

            with patch("src.ui.components.agent_workbench.get_api_client", side_effect=_e2e_factory):
                at = AppTest.from_string(_WORKBENCH_HARNESS)
                at.session_state["ui_api_base_url"] = "https://ops.example.com"
                at.session_state["ui_is_authenticated"] = True
                at.session_state["ui_role"] = "SUPERVISOR"
                at.session_state["ui_api_key"] = sup_key
                at.run()

                # Inspect seeded OPEN ticket
                next(b for b in at.button if b.label == "Inspect").click().run()
                self.assertEqual(at.session_state["ui_selected_ticket"], ticket_num)
                self.assertIn("Status: **OPEN**", self._all_rendered_text(at))

                # 1. OPEN -> ASSIGNED via Supervisor Assign Agent
                _ti_by_label(at, "Assign To Agent").input("Agent_Priya")
                _ta_by_label(at, "Assignment Notes").input("Initial assignment")
                _cb_by_label(at, "I confirm assigning").check().run()
                next(b for b in at.button if b.label == "Assign Ticket").click().run()
                self.assertIn("Status: **ASSIGNED**", self._all_rendered_text(at))
                self.assertIn("TICKET_ASSIGNED", self._all_rendered_text(at))
                self.assertIn("STATUS_CHANGE", self._all_rendered_text(at))

                # 2. ASSIGNED -> IN_PROGRESS via HITL LLM summary + human-approved reply
                next(b for b in at.button if b.label == "Generate AI Summary").click().run()
                self.assertIn("Deterministic Template Fallback", self._all_rendered_text(at))
                at.checkbox[0].check().run()
                next(b for b in at.button if b.label == "Send Approved Reply").click().run()
                after_reply = self._all_rendered_text(at)
                self.assertIn("Status: **IN_PROGRESS**", after_reply)
                self.assertIn("AGENT_REPLY", after_reply)
                detail_after_reply = fastapi_client.get(
                    f"/api/v1/tickets/{ticket_num}", headers={"X-API-Key": sup_key}
                ).json()
                self.assertTrue(detail_after_reply["response_sla_frozen"])
                self.assertEqual(detail_after_reply["response_sla_status"], "ON_TRACK")

                # 3. IN_PROGRESS -> ESCALATED by Agent WITHOUT priority change
                at.session_state["ui_role"] = "AGENT"
                at.session_state["ui_api_key"] = agent_key
                at.run()
                _ta_by_label(at, "Escalation Reason").input("Settlement delay needs review")
                _cb_by_label(at, "I confirm escalating").check().run()
                next(b for b in at.button if b.label == "Escalate Ticket").click().run()
                esc_call = [c for c in recorded_calls if c["path"].endswith("/escalate")][-1]
                self.assertEqual(esc_call["status_code"], 200)
                self.assertNotIn("new_priority", esc_call["body"])
                self.assertIn("Status: **ESCALATED**", self._all_rendered_text(at))
                self.assertIn("ESCALATED", self._all_rendered_text(at))

                # 4. Spoofed Supervisor UI with AGENT_API_KEY MUST be rejected by real backend with 403
                at.session_state["ui_role"] = "SUPERVISOR"
                at.run()
                _ti_by_label(at, "Assign To Agent").input("Bypass_Try")
                _cb_by_label(at, "I confirm assigning").check().run()
                next(b for b in at.button if b.label == "Assign Ticket").click().run()
                self.assertIn("Access denied (403)", self._all_rendered_text(at))
                self.assertEqual(_ti_by_label(at, "Assign To Agent").value, "Bypass_Try")

                _ta_by_label(at, "Override Reason").input("Attempted bypass override")
                _cb_by_label(at, "I confirm overriding ticket priority").check().run()
                next(b for b in at.button if b.label == "Apply Priority Override").click().run()
                self.assertIn("Access denied (403)", self._all_rendered_text(at))
                self.assertEqual(_ta_by_label(at, "Override Reason").value, "Attempted bypass override")

                # 5. Real Option A 409 Conflict: LOW -> CRITICAL rejects narrowing frozen Response SLA
                at.session_state["ui_api_key"] = sup_key
                at.run()
                _sb_by_label(at, "New Priority *").set_value("CRITICAL")
                _ta_by_label(at, "Override Reason").input("Urgent CRITICAL upgrade")
                _cb_by_label(at, "I confirm overriding ticket priority").check().run()
                next(b for b in at.button if b.label == "Apply Priority Override").click().run()
                opt_a_text = self._all_rendered_text(at)
                self.assertIn("Action not permitted in current ticket state (409)", opt_a_text)
                self.assertIn("already-frozen Response SLA", opt_a_text)
                self.assertEqual(_ta_by_label(at, "Override Reason").value, "Urgent CRITICAL upgrade")

                # 6. Real SUPERVISOR_API_KEY: Priority Override LOW -> HIGH succeeds (200) & recalculates SLA
                _sb_by_label(at, "New Priority *").set_value("HIGH")
                _ta_by_label(at, "Override Reason").input("Verified priority upgrade")
                _cb_by_label(at, "I confirm overriding ticket priority").check().run()
                next(b for b in at.button if b.label == "Apply Priority Override").click().run()
                self.assertIn("Priority: **HIGH**", self._all_rendered_text(at))
                self.assertIn("PRIORITY_OVERRIDE", self._all_rendered_text(at))
                detail_after_high = fastapi_client.get(
                    f"/api/v1/tickets/{ticket_num}", headers={"X-API-Key": sup_key}
                ).json()
                new_res_dl = datetime.fromisoformat(
                    detail_after_high["sla_resolution_deadline"].replace("Z", "+00:00")
                )
                self.assertLess(new_res_dl, initial_res_deadline)
                self.assertTrue(detail_after_high["response_sla_frozen"])
                self.assertEqual(detail_after_high["response_sla_status"], "ON_TRACK")

                # 7. Supervisor Escalate with Priority Change (HIGH -> MEDIUM) succeeds cleanly
                esc_sb = _sb_by_label(at, "Optional Priority Change (Supervisor Only)")
                esc_sb.select("MEDIUM")
                _ta_by_label(at, "Escalation Reason").input("Supervisor escalation with medium window")
                _cb_by_label(at, "I confirm escalating").check().run()
                next(b for b in at.button if b.label == "Escalate Ticket").click().run()
                self.assertIn("Priority: **MEDIUM**", self._all_rendered_text(at))

                # 8. ESCALATED -> RESOLVED (freezes Resolution SLA permanently)
                _ta_by_label(at, "Resolution Note").input("Duplicate charge reversed")
                _cb_by_label(at, "I confirm this ticket is resolved").check().run()
                next(b for b in at.button if b.label == "Resolve Ticket").click().run()
                self.assertIn("Status: **RESOLVED**", self._all_rendered_text(at))
                self.assertIn("Resolution SLA: ON_TRACK (Frozen: Yes)", self._all_rendered_text(at))
                self.assertIn("RESOLVED", self._all_rendered_text(at))

                # 9. Invalid active transition rejected with real 409 by FastAPI on RESOLVED ticket
                invalid_post = fastapi_client.post(
                    f"/api/v1/tickets/{ticket_num}/resolve",
                    json={},
                    headers={"X-API-Key": sup_key},
                )
                self.assertEqual(invalid_post.status_code, 409)

                # 10. RESOLVED -> CLOSED preserves frozen SLAs & locks all mutations except Summarize
                _ta_by_label(at, "Closing Notes").input("Confirmed settled with customer")
                _cb_by_label(at, "I confirm closing").check().run()
                next(b for b in at.button if b.label == "Close Ticket").click().run()
                closed_text = self._all_rendered_text(at)
                self.assertIn("Status: **CLOSED**", closed_text)
                self.assertIn("CLOSED", closed_text)
                detail_closed = fastapi_client.get(
                    f"/api/v1/tickets/{ticket_num}", headers={"X-API-Key": sup_key}
                ).json()
                self.assertTrue(detail_closed["response_sla_frozen"])
                self.assertTrue(detail_closed["resolution_sla_frozen"])
                self.assertEqual(
                    [ev["event_type"] for ev in detail_closed["events"]],
                    [
                        "TICKET_CREATED",
                        "TICKET_ASSIGNED",
                        "STATUS_CHANGE",
                        "AGENT_REPLY",
                        "ESCALATED",
                        "PRIORITY_OVERRIDE",
                        "ESCALATED",
                        "PRIORITY_OVERRIDE",
                        "RESOLVED",
                        "CLOSED",
                    ],
                )

                # 11. Sign out clears all auth secrets and transient workbench keys, preserving ui_api_base_url
                snap = dict(at.session_state._state.filtered_state)
                cleaned = sign_out_staff(snap)
                self.assertEqual(cleaned["ui_api_base_url"], "https://ops.example.com")
                self.assertFalse(cleaned["ui_is_authenticated"])
                self.assertEqual(cleaned["ui_api_key"], "")
                self.assertIsNone(cleaned["ui_selected_ticket"])
                self.assertEqual(cleaned["ui_llm_drafts"], {})
                self.assertFalse(
                    any(
                        isinstance(k, str)
                        and (
                            k.startswith("_workbench_")
                            or k.startswith("workbench_reply_")
                            or k.startswith("workbench_lifecycle_")
                        )
                        for k in cleaned.keys()
                    )
                )

    def test_adr0006_full_ui_package_import_isolation_audit(self):
        script = "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {str(ROOT)!r})",
                "import src.ui.api_client",
                "import src.ui.state",
                "import src.ui.app",
                "import src.ui.components.sidebar",
                "import src.ui.components.kpi_header",
                "import src.ui.components.sla_badges",
                "import src.ui.components.customer_portal",
                "import src.ui.components.workbench_logic",
                "import src.ui.components.agent_workbench",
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
                "assert not leaks, f'ADR 0006 violation across src.ui: {leaks}'",
                "print('ALL_UI_MODULES_ISOLATION_OK')",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("ALL_UI_MODULES_ISOLATION_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
