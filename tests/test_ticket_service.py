"""Unit & PostgreSQL 16 integration tests for src/services/ticket_service.py (Phase 5 Step 5.6)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from sqlalchemy import event, func, select
from sqlalchemy.orm import Session, sessionmaker

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database.models import Customer, Ticket, TicketEvent, TicketMessage
from src.database.session import Base, SessionLocal, check_db_connection, create_db_engine, engine
from src.services.prediction_service import get_prediction_service
from src.services.ticket_service import (
    InvalidStateTransitionError,
    TicketNotFoundError,
    TicketService,
)


class _StubPredictionService:
    """Fast deterministic predictor stub for lifecycle/edge-case unit tests."""

    def __init__(self, category="PAYMENT", priority="HIGH", cat_conf=0.92, prio_conf=0.88):
        self.category = category
        self.priority = priority
        self.cat_conf = cat_conf
        self.prio_conf = prio_conf

    def predict_and_route(
        self,
        subject=None,
        description=None,
        text=None,
        priority_override=None,
        created_at=None,
    ):
        from src.services.routing_service import route_ticket

        if not (isinstance(subject, str) and subject.strip()) and not (
            isinstance(description, str) and description.strip()
        ):
            raise ValueError("Ticket text cannot be empty.")

        routed = route_ticket(
            category=self.category,
            predicted_priority=self.priority,
            category_confidence=self.cat_conf,
            priority_confidence=self.prio_conf,
            priority_override=priority_override,
            created_at=created_at,
        )
        return {
            "predicted_category": self.category,
            "category_confidence": self.cat_conf,
            "predicted_priority": self.priority,
            "priority_confidence": self.prio_conf,
            "requires_human_review": routed["requires_human_review"],
            "priority": routed["priority"],
            "department": routed["department"],
            "sla_response_deadline": routed["sla_response_deadline"],
            "sla_resolution_deadline": routed["sla_resolution_deadline"],
            "sla_status": routed["sla_status"],
            "response_sla_status": routed["response_sla_status"],
            "resolution_sla_status": routed["resolution_sla_status"],
            "latency_ms": 1.25,
        }


class TestTicketService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real_predictor = get_prediction_service()
        cls.real_predictor.load_models()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "ticket_service_test.db"
        self.engine = create_db_engine(f"sqlite:///{self.db_path}")

        # Enable SQLAlchemy's standard pysqlite BEGIN handling in this test fixture
        # so SQLite does not auto-commit on RELEASE SAVEPOINT during rollback tests.
        @event.listens_for(self.engine, "connect")
        def _sqlite_connect(dbapi_connection, _connection_record):
            dbapi_connection.isolation_level = None

        @event.listens_for(self.engine, "begin")
        def _sqlite_begin(conn):
            conn.exec_driver_sql("BEGIN")

        Base.metadata.create_all(bind=self.engine)
        self.Session = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )
        self.real_svc = TicketService(prediction_service=self.real_predictor)
        self.stub_svc = TicketService(prediction_service=_StubPredictionService())

    def tearDown(self):
        self.engine.dispose()
        self._tmp.cleanup()

    def test_create_ticket_end_to_end_real_ml_and_customer_reuse(self):
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        with self.Session() as db:
            first = self.real_svc.create_ticket(
                db,
                customer_name="Rahul Kumar",
                customer_email="Rahul@Example.com",
                subject="Charged twice ORD-88123",
                description="I was charged ₹2,499 twice on my Visa card for ORD-88123.",
                created_at=t0,
            )
            second = self.real_svc.create_ticket(
                db,
                customer_name="Rahul Kumar",
                customer_email="rahul@example.com",
                subject="Cancel order ORD-77123",
                description="Please cancel ORD-77123 before BlueDart picks it up.",
                created_at=t0 + timedelta(minutes=5),
            )

            self.assertEqual(first["ticket_number"], f"CS-{10000 + first['id']}")
            self.assertEqual(first["predicted_category"], "PAYMENT")
            self.assertEqual(first["department"], "PAYMENTS")
            self.assertLess(first["inference_latency_ms"], 50.0)
            self.assertEqual(first["customer_id"], second["customer_id"])
            self.assertEqual([m["sender_type"] for m in first["messages"]], ["CUSTOMER"])
            self.assertEqual([e["event_type"] for e in first["events"]], ["TICKET_CREATED"])

    def test_low_confidence_creation_override_and_fast_fail_on_invalid_input(self):
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        with self.Session() as db:
            with self.assertRaises(ValueError):
                self.real_svc.create_ticket(
                    db,
                    customer_name="Bad Input",
                    customer_email="bad@example.com",
                    subject="   ",
                    description="!!! ???",
                    created_at=t0,
                )
            self.assertEqual(len(db.scalars(select(Customer)).all()), 0)

            noisy = self.real_svc.create_ticket(
                db,
                customer_name="Asha",
                customer_email="asha@example.com",
                subject="Random note",
                description="purple banana moon xylophone elephant zebra",
                created_at=t0,
            )
            self.assertTrue(noisy["requires_human_review"])
            self.assertEqual(noisy["department"], "TECHNICAL")
            self.assertEqual(noisy["priority"], "MEDIUM")

            overridden = self.real_svc.create_ticket(
                db,
                customer_name="Asha",
                customer_email="asha@example.com",
                subject="Urgent help",
                description="My refund for ORD-12900 is delayed 15 days.",
                priority_override="CRITICAL",
                created_at=t0,
                triggered_by="Supervisor_1",
            )
            self.assertEqual(overridden["priority"], "CRITICAL")
            self.assertEqual(overridden["priority_override"], "CRITICAL")
            self.assertNotEqual(overridden["predicted_priority"], None)
            self.assertEqual(
                overridden["sla_resolution_deadline"],
                t0 + timedelta(hours=4),
            )
            self.assertEqual(
                [e["event_type"] for e in overridden["events"]],
                ["TICKET_CREATED", "PRIORITY_OVERRIDE"],
            )

    def test_full_lifecycle_dual_sla_freeze_and_historical_breach_preservation(self):
        t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
        with self.Session() as db:
            # HIGH SLA: Response 4h, Resolution 12h
            created = self.stub_svc.create_ticket(
                db,
                customer_name="Priya",
                customer_email="priya@example.com",
                subject="Payment stuck",
                description="Payment deducted but order pending.",
                created_at=t0,
            )
            t_num = created["ticket_number"]

            assigned = self.stub_svc.assign_ticket(
                db, t_num, "Agent_Arjun", now=t0 + timedelta(minutes=30)
            )
            self.assertEqual(assigned["status"], "ASSIGNED")
            self.assertEqual(assigned["assigned_to"], "Agent_Arjun")

            # Late first reply at +5h (> 4h Response SLA): freezes Response SLA as BREACHED
            replied = self.stub_svc.post_agent_reply(
                db,
                t_num,
                "Investigating with payment gateway.",
                agent_name="Agent_Arjun",
                reply_at=t0 + timedelta(hours=5),
            )
            self.assertEqual(replied["status"], "IN_PROGRESS")
            self.assertTrue(replied["response_sla_frozen"])
            self.assertTrue(replied["response_sla_breached"])
            self.assertEqual(replied["response_sla_status"], "BREACHED")
            self.assertEqual(replied["resolution_sla_status"], "ON_TRACK")

            escalated = self.stub_svc.escalate_ticket(
                db,
                t_num,
                "Gateway timeout requires L2 review",
                triggered_by="Agent_Arjun",
                now=t0 + timedelta(hours=6),
            )
            self.assertEqual(escalated["status"], "ESCALATED")

            # Resolve at +8h (< 12h Resolution SLA): freezes Resolution SLA ON_TRACK
            resolved = self.stub_svc.resolve_ticket(
                db,
                t_num,
                resolution_note="Reversed duplicate charge.",
                triggered_by="L2_Vikram",
                resolved_at=t0 + timedelta(hours=8),
            )
            self.assertEqual(resolved["status"], "RESOLVED")
            self.assertTrue(resolved["resolution_sla_frozen"])
            self.assertFalse(resolved["resolution_sla_breached"])
            self.assertEqual(resolved["resolution_sla_status"], "ON_TRACK")
            self.assertTrue(resolved["response_sla_breached"])
            self.assertEqual(resolved["response_sla_status"], "BREACHED")

            # Query 3 days later: Response breach remains permanently preserved
            later = self.stub_svc.get_ticket(db, t_num, now=t0 + timedelta(hours=72))
            self.assertEqual(later["response_sla_status"], "BREACHED")
            self.assertTrue(later["response_sla_breached"])
            self.assertEqual(later["resolution_sla_status"], "ON_TRACK")
            self.assertFalse(later["resolution_sla_breached"])

            closed = self.stub_svc.close_ticket(db, t_num, now=t0 + timedelta(hours=9))
            self.assertEqual(closed["status"], "CLOSED")
            self.assertEqual(
                [e["event_type"] for e in closed["events"]],
                [
                    "TICKET_CREATED",
                    "TICKET_ASSIGNED",
                    "STATUS_CHANGE",
                    "AGENT_REPLY",
                    "ESCALATED",
                    "RESOLVED",
                    "CLOSED",
                ],
            )

    def test_priority_override_sla_freeze_and_option_a_rules(self):
        t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
        crit_svc = TicketService(prediction_service=_StubPredictionService(priority="CRITICAL"))
        low_svc = TicketService(prediction_service=_StubPredictionService(priority="LOW"))

        with self.Session() as db:
            # 1. Active CRITICAL ticket already missed 1h Response SLA at +2h -> downgrade to LOW
            # must preserve old sla_response_deadline (+1h) so historical BREACHED is never erased.
            t_breached = crit_svc.create_ticket(
                db,
                customer_name="User1",
                customer_email="u1@example.com",
                subject="Urgent",
                description="Urgent error",
                created_at=t0,
            )
            downgraded = crit_svc.override_priority(
                db,
                t_breached["ticket_number"],
                "LOW",
                now=t0 + timedelta(hours=2),
            )
            self.assertEqual(downgraded["predicted_priority"], "CRITICAL")
            self.assertEqual(downgraded["priority"], "LOW")
            self.assertEqual(downgraded["sla_response_deadline"], t0 + timedelta(hours=1))
            self.assertEqual(downgraded["sla_resolution_deadline"], t0 + timedelta(hours=48))
            self.assertTrue(downgraded["response_sla_breached"])
            self.assertEqual(downgraded["response_sla_status"], "BREACHED")

            # 2. Option A post-reply LOW (24h resp) replied at +2h (ON_TRACK),
            # then upgraded to CRITICAL (4h res < 24h resp): would flip +2h reply into BREACHED -> blocked!
            t_post_reply_conflict = low_svc.create_ticket(
                db,
                customer_name="User2",
                customer_email="u2@example.com",
                subject="Order info",
                description="Where is package",
                created_at=t0,
            )
            low_svc.post_agent_reply(
                db,
                t_post_reply_conflict["ticket_number"],
                "Looking into it.",
                reply_at=t0 + timedelta(hours=2),
            )
            with self.assertRaises(InvalidStateTransitionError):
                low_svc.override_priority(
                    db,
                    t_post_reply_conflict["ticket_number"],
                    "CRITICAL",
                    now=t0 + timedelta(hours=2, minutes=30),
                )

            # 3. Option A post-reply LOW replied very fast at +15m (ON_TRACK under both 24h and 1h)
            # -> upgrade to CRITICAL preserves exact ON_TRACK Response SLA & updates Resolution to +4h.
            t_fast_reply = low_svc.create_ticket(
                db,
                customer_name="User3",
                customer_email="u3@example.com",
                subject="Order info 2",
                description="Quick check",
                created_at=t0,
            )
            low_svc.post_agent_reply(
                db,
                t_fast_reply["ticket_number"],
                "Replied immediately.",
                reply_at=t0 + timedelta(minutes=15),
            )
            upgraded = low_svc.override_priority(
                db,
                t_fast_reply["ticket_number"],
                "CRITICAL",
                now=t0 + timedelta(minutes=20),
            )
            self.assertEqual(upgraded["priority"], "CRITICAL")
            self.assertEqual(upgraded["response_sla_status"], "ON_TRACK")
            self.assertFalse(upgraded["response_sla_breached"])
            self.assertEqual(upgraded["sla_resolution_deadline"], t0 + timedelta(hours=4))

            # 4. Priority overrides rejected on RESOLVED and CLOSED
            low_svc.resolve_ticket(
                db, t_fast_reply["ticket_number"], resolved_at=t0 + timedelta(hours=1)
            )
            with self.assertRaises(InvalidStateTransitionError):
                low_svc.override_priority(db, t_fast_reply["ticket_number"], "HIGH")
            low_svc.close_ticket(db, t_fast_reply["ticket_number"], now=t0 + timedelta(hours=2))
            with self.assertRaises(InvalidStateTransitionError):
                low_svc.override_priority(db, t_fast_reply["ticket_number"], "MEDIUM")

    def test_disallow_agent_reply_on_resolved_and_closed_and_illegal_transitions(self):
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        with self.Session() as db:
            t = self.stub_svc.create_ticket(
                db,
                customer_name="Dev",
                customer_email="dev@example.com",
                subject="Bug",
                description="Checkout bug",
                created_at=t0,
            )
            t_num = t["ticket_number"]

            # Cannot close OPEN ticket before resolving
            with self.assertRaises(InvalidStateTransitionError):
                self.stub_svc.close_ticket(db, t_num)

            self.stub_svc.resolve_ticket(db, t_num, resolved_at=t0 + timedelta(hours=1))

            # Cannot reply, assign, escalate, or re-resolve RESOLVED ticket
            with self.assertRaises(InvalidStateTransitionError):
                self.stub_svc.post_agent_reply(db, t_num, "Follow-up", reply_at=t0 + timedelta(hours=2))
            with self.assertRaises(InvalidStateTransitionError):
                self.stub_svc.assign_ticket(db, t_num, "Agent_X")
            with self.assertRaises(InvalidStateTransitionError):
                self.stub_svc.escalate_ticket(db, t_num, "Too late")
            with self.assertRaises(InvalidStateTransitionError):
                self.stub_svc.resolve_ticket(db, t_num, resolved_at=t0 + timedelta(hours=2))

            self.stub_svc.close_ticket(db, t_num, now=t0 + timedelta(hours=2))
            with self.assertRaises(InvalidStateTransitionError):
                self.stub_svc.post_agent_reply(db, t_num, "Closed reply", reply_at=t0 + timedelta(hours=3))

            with self.assertRaises(TicketNotFoundError):
                self.stub_svc.get_ticket(db, "CS-99999")

    def test_transaction_ownership_commit_true_vs_commit_false(self):
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

        # 1. commit=True rolls back entire transaction on failure
        with self.Session() as db:
            with patch.object(
                self.stub_svc.events,
                "add_event",
                side_effect=RuntimeError("Audit insert failure"),
            ):
                with self.assertRaises(RuntimeError):
                    self.stub_svc.create_ticket(
                        db,
                        customer_name="Rollback User",
                        customer_email="rb@example.com",
                        subject="Failure",
                        description="Should roll back completely",
                        created_at=t0,
                        commit=True,
                    )
        with self.Session() as verify_db:
            self.assertEqual(len(verify_db.scalars(select(Customer)).all()), 0)
            self.assertEqual(len(verify_db.scalars(select(Ticket)).all()), 0)

        # 2. commit=False does NOT commit and does NOT wipe caller's outer work on error
        with self.Session() as db_outer:
            t1 = self.stub_svc.create_ticket(
                db_outer,
                customer_name="Outer User",
                customer_email="outer@example.com",
                subject="First ticket",
                description="Part 1",
                created_at=t0,
                commit=False,
            )
            # Independent session must NOT see t1 yet
            with self.Session() as other_db:
                self.assertEqual(len(other_db.scalars(select(Ticket)).all()), 0)

            # Second operation fails with commit=False: outer transaction remains intact for caller
            with self.assertRaises(InvalidStateTransitionError):
                self.stub_svc.close_ticket(db_outer, t1["ticket_number"], commit=False)

            # Caller can still commit t1 atomically
            db_outer.commit()

        with self.Session() as final_db:
            self.assertEqual(len(final_db.scalars(select(Ticket)).all()), 1)

    def test_list_tickets_and_analytics_summary(self):
        t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
        with self.Session() as db:
            t1 = self.stub_svc.create_ticket(
                db,
                customer_name="A",
                customer_email="a@example.com",
                subject="One",
                description="First",
                created_at=t0,
            )
            self.stub_svc.resolve_ticket(
                db, t1["ticket_number"], resolved_at=t0 + timedelta(hours=4)
            )
            self.stub_svc.create_ticket(
                db,
                customer_name="B",
                customer_email="b@example.com",
                subject="Two",
                description="Second",
                created_at=t0,
            )

            listing = self.stub_svc.list_tickets(db, now=t0 + timedelta(hours=10))
            self.assertEqual(listing["total"], 2)
            self.assertEqual(len(listing["items"]), 2)

            summary = self.stub_svc.get_analytics_summary(db, now=t0 + timedelta(hours=10))
            self.assertEqual(summary["total_tickets"], 2)
            self.assertEqual(summary["open_tickets"], 1)
            self.assertEqual(summary["high_critical_open"], 1)
            self.assertEqual(summary["mttr_hours"], 4.0)
            self.assertEqual(summary["mttr_by_category"], {"PAYMENT": 4.0})
            self.assertEqual(summary["mttr_by_department"], {"PAYMENTS": 4.0})
            self.assertEqual(summary["live_sla_counts"]["BREACHED"], 1)
            self.assertEqual(summary["live_sla_counts"]["ON_TRACK"], 1)

    def test_detailed_mttr_analytics_edge_cases(self):
        t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
        ist = timezone(timedelta(hours=5, minutes=30))

        with self.Session() as db:
            # 1. Empty dataset -> None overall, {} grouped
            empty_summary = self.stub_svc.get_analytics_summary(db, now=t0)
            self.assertIsNone(empty_summary["mttr_hours"])
            self.assertEqual(empty_summary["mttr_by_category"], {})
            self.assertEqual(empty_summary["mttr_by_department"], {})

            # 2. Unresolved-only dataset -> None overall, {} grouped
            open_t = self.stub_svc.create_ticket(
                db,
                customer_name="Open User",
                customer_email="open@example.com",
                subject="Open issue",
                description="Still open.",
                created_at=t0,
            )
            unresolved_summary = self.stub_svc.get_analytics_summary(db, now=t0 + timedelta(hours=1))
            self.assertEqual(unresolved_summary["total_tickets"], 1)
            self.assertIsNone(unresolved_summary["mttr_hours"])
            self.assertEqual(unresolved_summary["mttr_by_category"], {})
            self.assertEqual(unresolved_summary["mttr_by_department"], {})

            # 3. Multiple resolved tickets across shared department (PAYMENT + REFUND -> PAYMENTS) & DELIVERY -> LOGISTICS
            # Resolve open_t (PAYMENT / PAYMENTS) in 2.0h using offset-aware +05:30 timestamp
            t0_ist_plus_2h = (t0 + timedelta(hours=2)).astimezone(ist)
            self.stub_svc.resolve_ticket(db, open_t["ticket_number"], resolved_at=t0_ist_plus_2h)

            pay_svc = TicketService(
                prediction_service=_StubPredictionService(category="PAYMENT", priority="HIGH")
            )
            t_pay2 = pay_svc.create_ticket(
                db,
                customer_name="Pay 2",
                customer_email="pay2@example.com",
                subject="Second payment",
                description="Payment issue 2.",
                created_at=t0,
            )
            pay_svc.resolve_ticket(db, t_pay2["ticket_number"], resolved_at=t0 + timedelta(hours=4))

            refund_svc = TicketService(
                prediction_service=_StubPredictionService(category="REFUND", priority="MEDIUM")
            )
            t_ref = refund_svc.create_ticket(
                db,
                customer_name="Ref 1",
                customer_email="ref1@example.com",
                subject="Refund pending",
                description="Refund not received.",
                created_at=t0,
            )
            refund_svc.resolve_ticket(db, t_ref["ticket_number"], resolved_at=t0 + timedelta(hours=6))

            del_svc = TicketService(
                prediction_service=_StubPredictionService(category="DELIVERY", priority="LOW")
            )
            t_del = del_svc.create_ticket(
                db,
                customer_name="Del 1",
                customer_email="del1@example.com",
                subject="Delayed parcel",
                description="Parcel delayed.",
                created_at=t0,
            )
            del_svc.resolve_ticket(
                db, t_del["ticket_number"], resolved_at=t0 + timedelta(hours=1, minutes=20)
            )

            # Resolved durations: PAYMENT=[2.0, 4.0] (avg 3.0), REFUND=[6.0] (avg 6.0),
            # PAYMENTS=[2.0, 4.0, 6.0] (avg 4.0), DELIVERY/LOGISTICS=[1.3333] (avg 1.33)
            # Overall=[2.0, 4.0, 6.0, 1.3333] -> 3.33
            multi_summary = self.stub_svc.get_analytics_summary(db, now=t0 + timedelta(hours=8))
            self.assertEqual(multi_summary["mttr_hours"], 3.33)
            self.assertEqual(
                multi_summary["mttr_by_category"],
                {"DELIVERY": 1.33, "PAYMENT": 3.0, "REFUND": 6.0},
            )
            self.assertEqual(
                multi_summary["mttr_by_department"],
                {"LOGISTICS": 1.33, "PAYMENTS": 4.0},
            )

            # 4. Naive datetimes, whitespace/blank predicted_category -> UNKNOWN, negative duration -> 0.0, null created_at skipped
            row_pay2 = self.stub_svc.tickets.get_by_ticket_number(db, t_pay2["ticket_number"])
            row_ref = self.stub_svc.tickets.get_by_ticket_number(db, t_ref["ticket_number"])
            assert row_pay2 is not None and row_ref is not None
            # Blank category -> UNKNOWN; lowercase whitespace -> handled; naive resolved_at earlier than created_at -> 0.0
            self.stub_svc.tickets.update_fields(
                db,
                row_pay2,
                predicted_category="   ",
                resolved_at=(t0 - timedelta(hours=2)).replace(tzinfo=None),
            )
            self.stub_svc.tickets.update_fields(
                db,
                row_ref,
                predicted_category=" refund ",
            )
            db.commit()

            edge_summary = self.stub_svc.get_analytics_summary(db, now=t0 + timedelta(hours=8))
            # Resolved durations now: PAYMENT=2.0, UNKNOWN=0.0, REFUND=6.0, DELIVERY=1.3333
            self.assertEqual(edge_summary["mttr_by_category"]["UNKNOWN"], 0.0)
            self.assertEqual(edge_summary["mttr_by_category"]["REFUND"], 6.0)
            self.assertEqual(edge_summary["mttr_by_category"]["PAYMENT"], 2.0)
            self.assertEqual(edge_summary["mttr_by_department"]["PAYMENTS"], 2.67)

        # 5. Verify null created_at / resolved_at guard directly if a mock/non-standard row had created_at=None
        from types import SimpleNamespace

        fake_rows = [
            SimpleNamespace(
                status="RESOLVED",
                priority="HIGH",
                predicted_category="PAYMENT",
                department="PAYMENTS",
                created_at=None,
                resolved_at=t0,
                sla_response_deadline=t0 + timedelta(hours=4),
                sla_resolution_deadline=t0 + timedelta(hours=12),
                first_responded_at=None,
            )
        ]
        with self.Session() as mock_db:
            with patch.object(self.stub_svc.tickets, "get_summary_counts", return_value={
                "total": 1, "by_status": {}, "by_priority": {}, "by_department": {}, "by_category": {}, "by_sla_status": {}
            }), patch.object(self.stub_svc, "_evaluate_ticket_sla", return_value={
                "sla_status": type("S", (), {"value": "ON_TRACK"})()
            }), patch.object(mock_db, "scalars", return_value=type("R", (), {"all": lambda self_: fake_rows})()):
                null_guard_summary = self.stub_svc.get_analytics_summary(mock_db, now=t0)
                self.assertIsNone(null_guard_summary["mttr_hours"])
                self.assertEqual(null_guard_summary["mttr_by_category"], {})
                self.assertEqual(null_guard_summary["mttr_by_department"], {})

    def test_customer_ticket_status_lookup_verification_and_sanitization(self):
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        with self.Session() as db:
            created = self.stub_svc.create_ticket(
                db,
                customer_name="Priya",
                customer_email="Priya@Example.com",
                customer_phone="9999999999",
                subject="Double debit ORD-88123",
                description="Charged twice on card.",
                created_at=t0,
            )
            t_num = created["ticket_number"]
            self.stub_svc.assign_ticket(
                db, t_num, "Agent_Secret", notes="Internal routing note", now=t0 + timedelta(minutes=5)
            )
            self.stub_svc.post_agent_reply(
                db,
                t_num,
                "We are investigating your charge.",
                agent_name="Agent_Secret",
                reply_at=t0 + timedelta(minutes=10),
            )
            self.stub_svc.override_priority(
                db,
                t_num,
                "CRITICAL",
                reason="Internal VIP escalation",
                now=t0 + timedelta(minutes=12),
            )
            # Populate internal LLM fields on ORM row directly
            row = self.stub_svc.tickets.get_by_ticket_number(db, t_num)
            assert row is not None
            self.stub_svc.tickets.update_fields(
                db,
                row,
                llm_summary="Internal AI summary.",
                suggested_response="Internal AI suggested draft.",
            )
            db.commit()

            # Valid lookup (case-insensitive email and ticket_number)
            status_out = self.stub_svc.get_customer_ticket_status(
                db,
                ticket_number=t_num.lower(),
                customer_email="  PRIYA@EXAMPLE.COM ",
                now=t0 + timedelta(minutes=15),
            )
            self.assertEqual(status_out["ticket_number"], t_num)
            self.assertEqual(status_out["priority"], "CRITICAL")
            self.assertEqual(status_out["status"], "IN_PROGRESS")
            self.assertEqual(len(status_out["messages"]), 2)
            self.assertEqual(
                [m["sender_type"] for m in status_out["messages"]],
                ["CUSTOMER", "AGENT"],
            )
            for forbidden in (
                "customer_id",
                "customer",
                "predicted_category",
                "predicted_priority",
                "priority_override",
                "category_confidence",
                "priority_confidence",
                "requires_human_review",
                "assigned_to",
                "events",
                "llm_summary",
                "suggested_response",
                "response_elapsed_ratio",
                "resolution_elapsed_ratio",
            ):
                self.assertNotIn(forbidden, status_out)

            # Wrong email, missing ticket, and raw numeric ID raise identical TicketNotFoundError
            err_messages: list[str] = []
            for kwargs in [
                {"ticket_number": t_num, "customer_email": "attacker@example.com"},
                {"ticket_number": "CS-99999", "customer_email": "priya@example.com"},
                {"ticket_number": str(created["id"]), "customer_email": "priya@example.com"},
            ]:
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(TicketNotFoundError) as ctx:
                        self.stub_svc.get_customer_ticket_status(db, **kwargs)
                    err_messages.append(str(ctx.exception))
            self.assertEqual(len(set(err_messages)), 1)

    def test_postgres_16_full_lifecycle_with_clean_rollback(self):
        if not check_db_connection(engine):
            self.skipTest("Live PostgreSQL 16 unreachable in current environment.")

        with engine.connect() as baseline_conn:
            before_customers = baseline_conn.scalar(select(func.count(Customer.id)))
            before_tickets = baseline_conn.scalar(select(func.count(Ticket.id)))
            before_msgs = baseline_conn.scalar(select(func.count(TicketMessage.id)))
            before_events = baseline_conn.scalar(select(func.count(TicketEvent.id)))

        connection = engine.connect()
        transaction = connection.begin()
        t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
        try:
            pg_session = Session(
                bind=connection,
                autocommit=False,
                autoflush=False,
                expire_on_commit=False,
            )
            try:
                created = self.real_svc.create_ticket(
                    pg_session,
                    customer_name="PG Integration Tester",
                    customer_email="pg_lifecycle_test@example.com",
                    subject="Charged twice ORD-88123",
                    description="I was charged ₹2,499 twice on my Visa card for ORD-88123.",
                    created_at=t0,
                    commit=False,
                )
                t_num = created["ticket_number"]
                self.assertEqual(created["predicted_category"], "PAYMENT")
                self.assertLess(created["inference_latency_ms"], 50.0)

                self.real_svc.assign_ticket(
                    pg_session, t_num, "PG_Agent", now=t0 + timedelta(minutes=10), commit=False
                )
                replied = self.real_svc.post_agent_reply(
                    pg_session,
                    t_num,
                    "Checking duplicate charge.",
                    agent_name="PG_Agent",
                    reply_at=t0 + timedelta(minutes=15),
                    commit=False,
                )
                self.assertEqual(replied["status"], "IN_PROGRESS")
                self.assertTrue(replied["response_sla_frozen"])

                overridden = self.real_svc.override_priority(
                    pg_session,
                    t_num,
                    "CRITICAL",
                    now=t0 + timedelta(minutes=20),
                    commit=False,
                )
                self.assertEqual(overridden["priority"], "CRITICAL")

                resolved = self.real_svc.resolve_ticket(
                    pg_session,
                    t_num,
                    resolved_at=t0 + timedelta(hours=2),
                    commit=False,
                )
                self.assertEqual(resolved["status"], "RESOLVED")
                self.assertEqual(resolved["resolution_sla_status"], "ON_TRACK")

                closed = self.real_svc.close_ticket(
                    pg_session, t_num, now=t0 + timedelta(hours=3), commit=False
                )
                self.assertEqual(closed["status"], "CLOSED")
                self.assertGreaterEqual(len(closed["events"]), 6)

                summary = self.real_svc.get_analytics_summary(
                    pg_session, now=t0 + timedelta(hours=3)
                )
                self.assertGreaterEqual(summary["total_tickets"], 1)
            finally:
                pg_session.close()
        finally:
            transaction.rollback()
            connection.close()

        # Also verify real PostgreSQL 16 commit=True atomic rollback on mid-creation failure
        with SessionLocal() as pg_rb_db:
            with patch.object(
                self.real_svc.events,
                "add_event",
                side_effect=RuntimeError("Simulated PG audit insert failure"),
            ):
                with self.assertRaises(RuntimeError):
                    self.real_svc.create_ticket(
                        pg_rb_db,
                        customer_name="PG Rollback User",
                        customer_email="pg_rollback_verify@example.com",
                        subject="Charged twice ORD-88123",
                        description="I was charged ₹2,499 twice on my Visa card for ORD-88123.",
                        created_at=t0,
                        commit=True,
                    )

        # Verify zero test rows remain in support_intelligence after rollback
        with engine.connect() as after_conn:
            self.assertEqual(after_conn.scalar(select(func.count(Customer.id))), before_customers)
            self.assertEqual(after_conn.scalar(select(func.count(Ticket.id))), before_tickets)
            self.assertEqual(after_conn.scalar(select(func.count(TicketMessage.id))), before_msgs)
            self.assertEqual(after_conn.scalar(select(func.count(TicketEvent.id))), before_events)


if __name__ == "__main__":
    unittest.main(verbosity=2)
