"""Unit and ADR 0006 import-isolation tests for src/ui/components/workbench_logic.py (Step 7.4.1)."""

from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.components.workbench_logic import (
    MAX_PAGE_LIMIT,
    UI_DEFAULT_PAGE_LIMIT,
    WORKBENCH_ACTIVE_STATES,
    WORKBENCH_STATUS_OPTIONS,
    build_escalate_priority_options,
    build_ticket_filter_params,
    filter_and_sort_queue_items,
    format_dual_sla_summary,
    format_lifecycle_action_receipt,
    format_llm_summary_result,
    format_ticket_detail_summary,
    format_timeline_entries,
    get_lifecycle_action_metadata,
    get_ticket_action_capabilities,
    is_draft_dirty,
    resolve_generated_draft_application,
    validate_assign_inputs,
    validate_close_inputs,
    validate_escalate_inputs,
    validate_priority_override_inputs,
    validate_reply_inputs,
    validate_resolve_inputs,
)


class TestWorkbenchFilterAndValidators(unittest.TestCase):
    def test_filter_params_defaults_customer_id_and_sla_flag(self):
        res, errs = build_ticket_filter_params()
        self.assertEqual(errs, [])
        self.assertEqual(res["api_params"], {"limit": UI_DEFAULT_PAGE_LIMIT, "offset": 0})
        self.assertEqual(UI_DEFAULT_PAGE_LIMIT, 25)
        self.assertIsNone(res["live_sla_filter"])

        # Valid normalized filters including customer_id string/int and dynamic SLA separation
        res_valid, errs_valid = build_ticket_filter_params(
            status=" open ",
            priority=" high ",
            department=" payments ",
            sla_status=" breached ",
            requires_human_review=True,
            customer_id=" 42 ",
            assigned_to="  Agent_One ",
            search=" ORD-88123 ",
            limit=50,
            offset=25,
        )
        self.assertEqual(errs_valid, [])
        self.assertEqual(res_valid["live_sla_filter"], "BREACHED")
        self.assertEqual(
            res_valid["api_params"],
            {
                "limit": 50,
                "offset": 25,
                "status": "OPEN",
                "priority": "HIGH",
                "department": "PAYMENTS",
                "requires_human_review": True,
                "customer_id": 42,
                "assigned_to": "Agent_One",
                "search": "ORD-88123",
            },
        )
        self.assertNotIn("sla_status", res_valid["api_params"])

        # Optional server SLA filter passes through only when explicitly enabled
        res_srv, errs_srv = build_ticket_filter_params(
            sla_status="ON_TRACK",
            use_server_sla_filter=True,
        )
        self.assertEqual(errs_srv, [])
        self.assertEqual(res_srv["api_params"]["sla_status"], "ON_TRACK")

        # Blank customer_id/strings omit cleanly
        res_blank, errs_blank = build_ticket_filter_params(
            customer_id="   ",
            assigned_to="   ",
            search="",
        )
        self.assertEqual(errs_blank, [])
        self.assertEqual(res_blank["api_params"], {"limit": 25, "offset": 0})

    def test_filter_params_rejects_invalid_customer_id_bounds_and_enums(self):
        for bad_cid in (0, -1, True, False, 1.5, "abc", "-5"):
            with self.subTest(bad_cid=bad_cid):
                _, errs = build_ticket_filter_params(customer_id=bad_cid)
                self.assertEqual(len(errs), 1)
                self.assertIn("Customer ID", errs[0])

        _, errs_all = build_ticket_filter_params(
            status="INVALID",
            priority="URGENT",
            department="SALES",
            sla_status="LATE",
            requires_human_review="yes",
            assigned_to="A" * 121,
            search="S" * 121,
            limit=MAX_PAGE_LIMIT + 1,
            offset=-1,
        )
        self.assertEqual(len(errs_all), 9)

        _, errs_bool_limit = build_ticket_filter_params(limit=True, offset=False)
        self.assertEqual(len(errs_bool_limit), 2)

    def test_all_six_action_validators_exact_backend_contracts(self):
        # Assign
        p_assign, e_assign = validate_assign_inputs(agent_name="  Priya  ", notes="   ")
        self.assertEqual(e_assign, [])
        self.assertEqual(p_assign, {"agent_name": "Priya", "notes": None})
        self.assertEqual(len(validate_assign_inputs(agent_name="", notes="x" * 1001)[1]), 2)
        self.assertEqual(len(validate_assign_inputs(agent_name="a" * 121)[1]), 1)

        # Reply
        p_reply, e_reply = validate_reply_inputs(message_body="  Investigating now. ")
        self.assertEqual(e_reply, [])
        self.assertEqual(p_reply, {"message_body": "Investigating now."})
        self.assertEqual(len(validate_reply_inputs(message_body="  ")[1]), 1)
        self.assertEqual(len(validate_reply_inputs(message_body="m" * 10001)[1]), 1)

        # Priority override (UI guard + Supervisor permission)
        p_ov_deny, e_ov_deny = validate_priority_override_inputs(
            new_priority="CRITICAL",
            allow_supervisor=False,
        )
        self.assertEqual(len(e_ov_deny), 1)
        self.assertIn("Supervisor", e_ov_deny[0])

        p_ov_ok, e_ov_ok = validate_priority_override_inputs(
            new_priority=" high ",
            reason="   ",
            allow_supervisor=True,
        )
        self.assertEqual(e_ov_ok, [])
        self.assertEqual(p_ov_ok, {"new_priority": "HIGH", "reason": None})
        self.assertEqual(
            len(
                validate_priority_override_inputs(
                    new_priority="URGENT",
                    reason="r" * 1001,
                    allow_supervisor=True,
                )[1]
            ),
            2,
        )

        # Escalate (Agent cannot set new_priority; Supervisor can)
        p_esc_agent, e_esc_agent = validate_escalate_inputs(
            reason="  SLA breach imminent ",
            new_priority="CRITICAL",
            allow_priority_change=False,
        )
        self.assertEqual(len(e_esc_agent), 1)
        self.assertIn("Supervisor", e_esc_agent[0])
        self.assertIsNone(p_esc_agent["new_priority"])

        p_esc_ok, e_esc_ok = validate_escalate_inputs(
            reason="VIP escalation",
            new_priority=" critical ",
            allow_priority_change=True,
        )
        self.assertEqual(e_esc_ok, [])
        self.assertEqual(p_esc_ok, {"reason": "VIP escalation", "new_priority": "CRITICAL"})

        # Resolve & Close
        self.assertEqual(validate_resolve_inputs(resolution_note="  ")[0], {"resolution_note": None})
        self.assertEqual(len(validate_resolve_inputs(resolution_note="r" * 2001)[1]), 1)
        self.assertEqual(validate_close_inputs(notes="   ")[0], {"notes": None})
        self.assertEqual(len(validate_close_inputs(notes="c" * 1001)[1]), 1)


class TestLifecycleMatrixAndLiveSLASorting(unittest.TestCase):
    def test_exhaustive_six_state_two_role_capability_and_403_409_precedence(self):
        for status in WORKBENCH_STATUS_OPTIONS:
            agent_caps = get_ticket_action_capabilities(status, is_supervisor=False)
            sup_caps = get_ticket_action_capabilities(status, is_supervisor=True)

            # Summarize is always allowed across all 6 states for both roles
            self.assertTrue(agent_caps["summarize"]["allowed"])
            self.assertTrue(sup_caps["summarize"]["allowed"])

            if status in WORKBENCH_ACTIVE_STATES:
                self.assertTrue(agent_caps["reply"]["allowed"])
                self.assertTrue(agent_caps["escalate"]["allowed"])
                self.assertTrue(agent_caps["resolve"]["allowed"])
                self.assertFalse(agent_caps["close"]["allowed"])
                self.assertEqual(agent_caps["close"]["expected_error_code"], 409)

                # Supervisor-only mutations blocked with 403 for Agent, allowed for Supervisor
                for act in ("assign", "priority_override", "escalate_with_priority"):
                    self.assertFalse(agent_caps[act]["allowed"])
                    self.assertEqual(agent_caps[act]["expected_error_code"], 403)
                    self.assertTrue(sup_caps[act]["allowed"])
                    self.assertIsNone(sup_caps[act]["expected_error_code"])
            elif status == "RESOLVED":
                self.assertTrue(agent_caps["close"]["allowed"])
                self.assertTrue(sup_caps["close"]["allowed"])
                for act in ("reply", "escalate", "resolve"):
                    self.assertEqual(agent_caps[act]["expected_error_code"], 409)
                    self.assertEqual(sup_caps[act]["expected_error_code"], 409)
                for act in ("assign", "priority_override", "escalate_with_priority"):
                    self.assertEqual(agent_caps[act]["expected_error_code"], 403)
                    self.assertEqual(sup_caps[act]["expected_error_code"], 409)
            elif status == "CLOSED":
                for act in ("reply", "escalate", "resolve", "close"):
                    self.assertEqual(agent_caps[act]["expected_error_code"], 409)
                    self.assertEqual(sup_caps[act]["expected_error_code"], 409)
                for act in ("assign", "priority_override", "escalate_with_priority"):
                    self.assertEqual(agent_caps[act]["expected_error_code"], 403)
                    self.assertEqual(sup_caps[act]["expected_error_code"], 409)

    def test_dynamic_live_sla_filtering_and_urgency_sorting(self):
        rows = [
            {
                "id": 1,
                "ticket_number": "CS-10001",
                "status": "RESOLVED",
                "sla_status": "BREACHED",
                "resolution_remaining_minutes": -120.0,
                "priority": "CRITICAL",
                "created_at": "2026-12-09T00:00:00+00:00",
            },
            {
                "id": 2,
                "ticket_number": "CS-10002",
                "status": "OPEN",
                "sla_status": "ON_TRACK",
                "resolution_remaining_minutes": 180.0,
                "priority": "CRITICAL",
                "created_at": "2026-12-09T01:00:00+00:00",
            },
            {
                "id": 3,
                "ticket_number": "CS-10003",
                "status": "IN_PROGRESS",
                "sla_status": "APPROACHING_DEADLINE",
                "resolution_remaining_minutes": 30.0,
                "priority": "HIGH",
                "created_at": "2026-12-09T01:00:00+00:00",
            },
            {
                "id": 4,
                "ticket_number": "CS-10004",
                "status": "ESCALATED",
                "sla_status": "BREACHED",
                "resolution_remaining_minutes": -45.0,
                "priority": "MEDIUM",
                "created_at": "2026-12-09T00:30:00+00:00",
            },
        ]

        ordered = filter_and_sort_queue_items(rows)
        # Active rows first: BREACHED -> APPROACHING_DEADLINE -> ON_TRACK; RESOLVED last
        self.assertEqual(
            [r["ticket_number"] for r in ordered],
            ["CS-10004", "CS-10003", "CS-10002", "CS-10001"],
        )

        breached_only = filter_and_sort_queue_items(rows, live_sla_filter="BREACHED")
        self.assertEqual([r["ticket_number"] for r in breached_only], ["CS-10004", "CS-10001"])

        with self.assertRaises(ValueError):
            filter_and_sort_queue_items(rows, live_sla_filter="UNKNOWN")

    def test_dirty_draft_dual_sla_detail_formatting_escaping_and_adr0006_isolation(self):
        self.assertFalse(is_draft_dirty("", "AI draft"))
        self.assertFalse(is_draft_dirty("  AI draft ", "AI draft"))
        self.assertTrue(is_draft_dirty("Agent edited draft", "AI draft"))
        self.assertTrue(is_draft_dirty("Manual reply", None))

        now = datetime(2026, 12, 9, 4, 0, tzinfo=timezone.utc)
        detail_payload = {
            "ticket_number": "cs-10005",
            "subject": "<script>alert(1)</script> Refund",
            "description": "Double debit & issue",
            "channel": "web",
            "status": "IN_PROGRESS",
            "priority": "HIGH",
            "department": "PAYMENTS",
            "assigned_to": "AGENT",
            "predicted_category": "PAYMENT",
            "predicted_priority": "HIGH",
            "category_confidence": 0.91,
            "priority_confidence": 0.84,
            "requires_human_review": False,
            "inference_latency_ms": 7.5,
            "customer": {
                "id": 5,
                "name": "Rahul <VIP>",
                "email": "rahul@example.com",
                "phone": "+91-999",
            },
            "sla_status": "APPROACHING_DEADLINE",
            "response_sla_status": "ON_TRACK",
            "response_sla_breached": False,
            "response_elapsed_ratio": 0.25,
            "response_remaining_minutes": 180.0,
            "response_sla_frozen": True,
            "resolution_sla_status": "APPROACHING_DEADLINE",
            "resolution_sla_breached": False,
            "resolution_elapsed_ratio": 0.80,
            "resolution_remaining_minutes": 120.0,
            "resolution_sla_frozen": False,
            "sla_response_deadline": "2026-12-09T06:00:00+00:00",
            "sla_resolution_deadline": "2026-12-09T06:00:00+00:00",
            "first_responded_at": "2026-12-09T02:00:00+00:00",
            "resolved_at": None,
            "created_at": "2026-12-09T01:00:00+00:00",
            "updated_at": "2026-12-09T02:00:00+00:00",
            "messages": [
                {
                    "sender_type": "CUSTOMER",
                    "message_body": "<b>Charged twice</b>",
                    "created_at": "2026-12-09T01:00:00+00:00",
                }
            ],
            "events": [
                {
                    "event_type": "AGENT_REPLY",
                    "old_value": "OPEN",
                    "new_value": "IN_PROGRESS",
                    "triggered_by": "AGENT",
                    "notes": "First agent reply <ok>",
                    "created_at": "2026-12-09T02:00:00+00:00",
                }
            ],
        }

        detail = format_ticket_detail_summary(detail_payload, now=now)
        self.assertEqual(detail["ticket_number"], "CS-10005")
        self.assertNotIn("<script>", detail["subject_html"])
        self.assertIn("&lt;script&gt;", detail["subject_html"])
        self.assertIn("&lt;VIP&gt;", detail["customer"]["name_html"])
        self.assertEqual(detail["ml"]["category_confidence_pct"], "91%")
        self.assertTrue(detail["dual_sla"]["response"]["frozen"])
        self.assertEqual(detail["dual_sla"]["response"]["countdown"], "SLA Met (Frozen)")
        self.assertEqual(detail["dual_sla"]["resolution"]["countdown"], "2h remaining")
        self.assertIn("&lt;b&gt;Charged twice&lt;/b&gt;", detail["timeline"]["messages"][0]["message_body_html"])
        self.assertIn("&lt;ok&gt;", detail["timeline"]["events"][0]["notes_html"])
        self.assertFalse(any("sentiment" in str(k).lower() for k in detail.keys()))

        # Subprocess isolation: pure workbench_logic must import ZERO backend, schemas, or streamlit
        script = "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {str(ROOT)!r})",
                "import src.ui.components.workbench_logic",
                "forbidden = (",
                "    'streamlit',",
                "    'src.ui.state',",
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
                "assert not leaks, f'Pure workbench_logic isolation failed: {leaks}'",
                "print('WORKBENCH_LOGIC_ISOLATION_OK')",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("WORKBENCH_LOGIC_ISOLATION_OK", proc.stdout)

    def test_format_llm_summary_result_and_draft_overwrite_resolution(self):
        formatted = format_llm_summary_result(
            {
                "ticket_number": "cs-10009",
                "summary": "Customer charged twice. Settlement verification needed.",
                "urgency_banner": "BREACHED: Immediate attention needed.",
                "suggested_action": "Inspect gateway settlement logs.",
                "suggested_reply": "Hello Priya, we are checking your transaction.",
                "source": "FALLBACK",
                "sla_target_hours": 4,
                "sla_deadline": "2026-12-09T12:00:00Z",
                "model_used": "template-fallback",
            }
        )
        self.assertEqual(formatted["ticket_number"], "CS-10009")
        self.assertEqual(formatted["source"], "fallback")
        self.assertEqual(formatted["source_label"], "Deterministic Template Fallback")
        self.assertEqual(formatted["sla_target_hours"], 4)
        self.assertEqual(formatted["sla_deadline_display"], "2026-12-09 12:00 UTC")
        self.assertEqual(formatted["model_used"], "template-fallback")

        # Empty draft applies automatically
        r1 = resolve_generated_draft_application(
            current_draft="",
            last_generated_reply=None,
            incoming_suggested_reply="AI reply v1",
        )
        self.assertEqual(r1["action"], "APPLY")
        self.assertFalse(r1["needs_confirmation"])
        self.assertEqual(r1["draft_text"], "AI reply v1")

        # Unedited previous AI draft updates automatically on regenerate
        r2 = resolve_generated_draft_application(
            current_draft="AI reply v1",
            last_generated_reply="AI reply v1",
            incoming_suggested_reply="AI reply v2",
        )
        self.assertEqual(r2["action"], "APPLY")
        self.assertFalse(r2["needs_confirmation"])
        self.assertEqual(r2["draft_text"], "AI reply v2")

        # Manually edited draft triggers CONFIRM_REPLACE and preserves custom text
        r3 = resolve_generated_draft_application(
            current_draft="My manual edited reply",
            last_generated_reply="AI reply v1",
            incoming_suggested_reply="AI reply v2",
        )
        self.assertEqual(r3["action"], "CONFIRM_REPLACE")
        self.assertTrue(r3["needs_confirmation"])
        self.assertEqual(r3["draft_text"], "My manual edited reply")
        self.assertEqual(r3["pending_suggested_reply"], "AI reply v2")

        # Manual draft typed BEFORE first AI call also requires confirmation
        r4 = resolve_generated_draft_application(
            current_draft="Manual note typed first",
            last_generated_reply=None,
            incoming_suggested_reply="AI reply v1",
        )
        self.assertEqual(r4["action"], "CONFIRM_REPLACE")
        self.assertTrue(r4["needs_confirmation"])
        self.assertEqual(r4["draft_text"], "Manual note typed first")
        self.assertEqual(r4["pending_suggested_reply"], "AI reply v1")

    def test_step_7_4_4_1_assign_guard_metadata_escalate_options_and_receipts(self):
        # Backward compatibility: omitting allow_supervisor defaults to allowed
        p_ok, e_ok = validate_assign_inputs(agent_name="Agent_Priya", notes="Routine routing")
        self.assertEqual(e_ok, [])
        self.assertEqual(p_ok, {"agent_name": "Agent_Priya", "notes": "Routine routing"})

        # Explicit Agent block via allow_supervisor=False
        p_deny, e_deny = validate_assign_inputs(
            agent_name="Agent_Priya",
            notes="Routing",
            allow_supervisor=False,
        )
        self.assertEqual(len(e_deny), 1)
        self.assertIn("Supervisor", e_deny[0])

        # Lifecycle metadata covers all 5 actions with confirmations
        meta = get_lifecycle_action_metadata()
        self.assertEqual(
            set(meta.keys()),
            {"assign", "priority_override", "escalate", "resolve", "close"},
        )
        self.assertTrue(meta["assign"]["supervisor_only"])
        self.assertTrue(meta["priority_override"]["supervisor_only"])
        self.assertFalse(meta["escalate"]["supervisor_only"])
        self.assertFalse(meta["resolve"]["supervisor_only"])
        self.assertFalse(meta["close"]["supervisor_only"])
        for action_meta in meta.values():
            self.assertTrue(action_meta["requires_confirmation"])
            self.assertTrue(bool(action_meta["confirmation_label"]))
            self.assertTrue(bool(action_meta["warning_text"]))

        # Escalation priority options: Agent gets ONLY None; Supervisor gets Keep Current + alternatives
        agent_opts = build_escalate_priority_options("HIGH", allow_priority_change=False)
        self.assertEqual(len(agent_opts), 1)
        self.assertIsNone(agent_opts[0]["value"])
        self.assertEqual(agent_opts[0]["label"], "Keep Current Priority (HIGH)")

        sup_opts = build_escalate_priority_options("high", allow_priority_change=True)
        self.assertIsNone(sup_opts[0]["value"])
        self.assertEqual(
            [opt["value"] for opt in sup_opts],
            [None, "CRITICAL", "MEDIUM", "LOW"],
        )
        all_opts = build_escalate_priority_options(None, allow_priority_change=True)
        self.assertEqual(
            [opt["value"] for opt in all_opts],
            [None, "CRITICAL", "HIGH", "MEDIUM", "LOW"],
        )

        # Receipt formatting for all 5 actions including SLA freeze flags and latest audit event
        base_payload = {
            "ticket_number": "cs-10012",
            "status": "ASSIGNED",
            "priority": "HIGH",
            "priority_override": None,
            "assigned_to": "Agent_Priya",
            "response_sla_status": "ON_TRACK",
            "response_sla_frozen": False,
            "resolution_sla_status": "APPROACHING_DEADLINE",
            "resolution_sla_frozen": False,
            "events": [
                {
                    "event_type": "TICKET_ASSIGNED",
                    "old_value": None,
                    "new_value": "Agent_Priya",
                    "triggered_by": "SUPERVISOR",
                    "notes": "Assigned by Supervisor",
                    "created_at": "2026-12-09T10:00:00+00:00",
                }
            ],
        }
        receipts_by_action = {
            "assign": base_payload,
            "priority_override": {
                **base_payload,
                "priority": "CRITICAL",
                "priority_override": "CRITICAL",
                "events": [
                    {
                        "event_type": "PRIORITY_OVERRIDE",
                        "old_value": "HIGH",
                        "new_value": "CRITICAL",
                        "triggered_by": "SUPERVISOR",
                        "notes": "VIP impact",
                        "created_at": "2026-12-09T10:05:00+00:00",
                    }
                ],
            },
            "escalate": {
                **base_payload,
                "status": "ESCALATED",
                "events": [
                    {
                        "event_type": "ESCALATED",
                        "old_value": "ASSIGNED",
                        "new_value": "ESCALATED",
                        "triggered_by": "AGENT",
                        "notes": "SLA breach imminent",
                        "created_at": "2026-12-09T10:10:00+00:00",
                    }
                ],
            },
            "resolve": {
                **base_payload,
                "status": "RESOLVED",
                "resolved_at": "2026-12-09T10:20:00+00:00",
                "resolution_sla_status": "ON_TRACK",
                "resolution_sla_frozen": True,
                "events": [
                    {
                        "event_type": "RESOLVED",
                        "old_value": "ESCALATED",
                        "new_value": "RESOLVED",
                        "triggered_by": "AGENT",
                        "notes": "Refund confirmed",
                        "created_at": "2026-12-09T10:20:00+00:00",
                    }
                ],
            },
            "close": {
                **base_payload,
                "status": "CLOSED",
                "resolved_at": "2026-12-09T10:20:00+00:00",
                "resolution_sla_frozen": True,
                "events": [],
            },
        }
        for act, ticket_payload in receipts_by_action.items():
            receipt = format_lifecycle_action_receipt(act, ticket_payload)
            self.assertEqual(receipt["action"], act)
            self.assertEqual(receipt["ticket_number"], "CS-10012")
            self.assertEqual(receipt["status"], ticket_payload["status"])
            self.assertEqual(receipt["priority"], ticket_payload["priority"])
            self.assertEqual(receipt["assigned_to"], "Agent_Priya")
            if ticket_payload["events"]:
                self.assertIn(ticket_payload["events"][-1]["event_type"], receipt["latest_event_summary"])
            else:
                self.assertIsNone(receipt["latest_event"])
                self.assertIsNone(receipt["latest_event_summary"])

        with self.assertRaises(ValueError):
            format_lifecycle_action_receipt("delete", base_payload)


if __name__ == "__main__":
    unittest.main(verbosity=2)
