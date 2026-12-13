"""Unit & PostgreSQL concurrency tests for src/database/repository.py (Phase 5 Step 5.5)."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database.models import Customer, Ticket
from src.database.repository import (
    CustomerRepository,
    ModelEvaluationRepository,
    TicketEventRepository,
    TicketMessageRepository,
    TicketRepository,
)
from src.database.seed import seed_model_evaluations
from src.database.session import Base, SessionLocal, check_db_connection, create_db_engine, engine


class TestDatabaseRepository(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "repo_test.db"
        self.engine = create_db_engine(f"sqlite:///{self.db_path}")
        Base.metadata.create_all(bind=self.engine)
        self.Session = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )
        self.customers = CustomerRepository()
        self.tickets = TicketRepository()
        self.messages = TicketMessageRepository()
        self.events = TicketEventRepository()
        self.evals = ModelEvaluationRepository()

    def tearDown(self):
        self.engine.dispose()
        self._tmp.cleanup()

    def test_customer_get_or_create_normalization_and_deduplication(self):
        with self.Session() as db:
            cust1, created1 = self.customers.get_or_create(
                db, name="  Rahul Kumar  ", email="  Rahul.Kumar@Example.COM  ", phone=" 9999999999 "
            )
            cust2, created2 = self.customers.get_or_create(
                db, name="Rahul K", email="rahul.kumar@example.com"
            )
            db.commit()

            self.assertTrue(created1)
            self.assertFalse(created2)
            self.assertEqual(cust1.id, cust2.id)
            self.assertEqual(cust1.email, "rahul.kumar@example.com")
            self.assertEqual(cust1.name, "Rahul Kumar")
            self.assertEqual(cust1.phone, "9999999999")

    def test_customer_savepoint_recovers_duplicate_email_and_preserves_outer_transaction(self):
        # Session A commits the email first
        with self.Session() as db_a:
            committed_cust, created = self.customers.get_or_create(
                db_a, name="First Writer", email="race@example.com"
            )
            db_a.commit()
            committed_id = committed_cust.id
            self.assertTrue(created)

        # Session B has prior work in its outer transaction, misses initial lookup (stale read),
        # hits IntegrityError inside begin_nested(), recovers via re-fetch, and commits outer work.
        with self.Session() as db_b:
            outer_before = self.customers.create(db_b, name="Outer Before", email="outer_before@example.com")

            real_get_by_email = self.customers.get_by_email
            calls = {"count": 0}

            def simulated_race_lookup(session, email):
                calls["count"] += 1
                if calls["count"] == 1:
                    return None
                return real_get_by_email(session, email)

            with patch.object(self.customers, "get_by_email", side_effect=simulated_race_lookup):
                recovered_cust, created_b = self.customers.get_or_create(
                    db_b, name="Second Writer", email="race@example.com"
                )

            outer_after = self.customers.create(db_b, name="Outer After", email="outer_after@example.com")
            db_b.commit()

            self.assertFalse(created_b)
            self.assertEqual(recovered_cust.id, committed_id)
            self.assertIsNotNone(outer_before.id)
            self.assertIsNotNone(outer_after.id)

        with self.Session() as verify_db:
            emails = sorted(verify_db.scalars(select(Customer.email)).all())
            self.assertEqual(emails, ["outer_after@example.com", "outer_before@example.com", "race@example.com"])

    def test_customer_get_or_create_reraises_non_duplicate_integrity_error(self):
        with self.Session() as db:
            with patch.object(db, "flush", side_effect=IntegrityError("INSERT", {}, Exception("NOT NULL failed"))):
                with self.assertRaises(IntegrityError):
                    self.customers.get_or_create(db, name="Valid Name", email="missing@example.com")

    def test_ticket_create_id_based_number_no_autocommit_and_relation_loading(self):
        now = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

        # Verify repository does NOT commit automatically
        with self.Session() as db_uncommitted:
            cust, _ = self.customers.get_or_create(db_uncommitted, name="Priya", email="priya@example.com")
            t_temp = self.tickets.create(
                db_uncommitted,
                customer_id=cust.id,
                subject="Payment double charge",
                description="Charged twice",
                predicted_category="PAYMENT",
                predicted_priority="HIGH",
                priority="HIGH",
                department="PAYMENTS",
                category_confidence=0.92,
                priority_confidence=0.88,
                requires_human_review=False,
                sla_response_deadline=now + timedelta(hours=4),
                sla_resolution_deadline=now + timedelta(hours=12),
            )
            self.assertTrue(t_temp.ticket_number.startswith("CS-"))
            db_uncommitted.rollback()

        with self.Session() as db_check:
            self.assertEqual(len(db_check.scalars(select(Ticket)).all()), 0)

        # Commit two tickets + messages + events and verify relations & sequential CS-XXXXX numbers
        with self.Session() as db:
            cust, _ = self.customers.get_or_create(db, name="Priya", email="priya@example.com")
            t1 = self.tickets.create(
                db,
                customer_id=cust.id,
                subject="Payment double charge",
                description="Charged twice on Visa card.",
                predicted_category="PAYMENT",
                predicted_priority="HIGH",
                priority="HIGH",
                department="PAYMENTS",
                category_confidence=0.92,
                priority_confidence=0.88,
                requires_human_review=False,
                sla_response_deadline=now + timedelta(hours=4),
                sla_resolution_deadline=now + timedelta(hours=12),
            )
            t2 = self.tickets.create(
                db,
                customer_id=cust.id,
                subject="Late delivery",
                description="Delayed parcel.",
                predicted_category="DELIVERY",
                predicted_priority="LOW",
                priority="LOW",
                department="LOGISTICS",
                category_confidence=0.85,
                priority_confidence=0.80,
                requires_human_review=False,
                sla_response_deadline=now + timedelta(hours=24),
                sla_resolution_deadline=now + timedelta(hours=48),
            )
            self.messages.add_message(db, t1.id, "CUSTOMER", "Please reverse extra charge.")
            self.messages.add_message(db, t1.id, "AGENT", "Checking with payments team.")
            self.events.add_event(db, t1.id, "TICKET_CREATED", new_value="OPEN", triggered_by="SYSTEM")
            self.events.add_event(db, t1.id, "AGENT_REPLY", old_value="OPEN", new_value="IN_PROGRESS", triggered_by="PriyaAgent")
            db.commit()

            expected_num_1 = f"CS-{10000 + t1.id}"
            expected_num_2 = f"CS-{10000 + t2.id}"
            self.assertEqual(t1.ticket_number, expected_num_1)
            self.assertEqual(t2.ticket_number, expected_num_2)
            self.assertNotEqual(t1.ticket_number, t2.ticket_number)

        with self.Session() as read_db:
            loaded = self.tickets.get_by_ticket_number(read_db, expected_num_1.lower(), include_relations=True)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.customer.email, "priya@example.com")
            self.assertEqual([m.sender_type for m in loaded.messages], ["CUSTOMER", "AGENT"])
            self.assertEqual([e.event_type for e in loaded.events], ["TICKET_CREATED", "AGENT_REPLY"])

    def test_list_filters_pagination_summary_and_immutable_field_guards(self):
        now = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        with self.Session() as db:
            cust, _ = self.customers.get_or_create(db, name="Vikram", email="vikram@example.com")
            # Insert LOW (48h) before CRITICAL (4h) to verify SLA deadline sorting puts CRITICAL first
            self.tickets.create(
                db,
                customer_id=cust.id,
                subject="General shipping question",
                description="Locker drop-off info",
                predicted_category="DELIVERY",
                predicted_priority="LOW",
                priority="LOW",
                department="LOGISTICS",
                category_confidence=0.82,
                priority_confidence=0.79,
                requires_human_review=False,
                sla_response_deadline=now + timedelta(hours=24),
                sla_resolution_deadline=now + timedelta(hours=48),
            )
            t_crit = self.tickets.create(
                db,
                customer_id=cust.id,
                subject="Urgent double payment error",
                description="Charged ₹5000 twice",
                predicted_category="PAYMENT",
                predicted_priority="CRITICAL",
                priority="CRITICAL",
                department="PAYMENTS",
                category_confidence=0.95,
                priority_confidence=0.60,
                requires_human_review=True,
                sla_response_deadline=now + timedelta(hours=1),
                sla_resolution_deadline=now + timedelta(hours=4),
            )
            db.commit()
            crit_id = t_crit.id

        with self.Session() as db:
            all_items, total = self.tickets.list_tickets(db, limit=1, offset=0)
            self.assertEqual(total, 2)
            self.assertEqual(len(all_items), 1)
            self.assertEqual(all_items[0].priority, "CRITICAL")
            self.assertEqual(all_items[0].customer.email, "vikram@example.com")

            filtered, f_total = self.tickets.list_tickets(
                db, department="PAYMENTS", requires_human_review=True, search="double payment"
            )
            self.assertEqual(f_total, 1)
            self.assertEqual(filtered[0].id, crit_id)

            summary = self.tickets.get_summary_counts(db)
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["by_department"], {"LOGISTICS": 1, "PAYMENTS": 1})

            with self.assertRaises(ValueError):
                self.tickets.list_tickets(db, limit=0)
            with self.assertRaises(ValueError):
                self.tickets.list_tickets(db, offset=-1)
            with self.assertRaises(ValueError):
                self.tickets.update_fields(db, filtered[0], ticket_number="CS-99999")
            with self.assertRaises(ValueError):
                self.tickets.update_fields(db, filtered[0], nonexistent_col="x")

    def test_append_only_design_and_model_evaluation_queries(self):
        self.assertFalse(hasattr(self.events, "delete"))
        self.assertFalse(hasattr(self.events, "update_fields"))
        self.assertFalse(hasattr(self.messages, "delete"))
        self.assertFalse(hasattr(self.tickets, "delete"))
        self.assertFalse(hasattr(self.customers, "delete"))

        with self.Session() as db:
            seed_model_evaluations(db)
            db.commit()

            all_rows = self.evals.list_all(db)
            cat_rows = self.evals.list_all(db, task_name="category")
            best = self.evals.get_best_models(db)

            self.assertEqual(len(all_rows), 8)
            self.assertEqual(len(cat_rows), 4)
            self.assertEqual(set(best.keys()), {"category", "priority"})
            self.assertEqual(best["category"].model_name, "LogisticRegression")
            self.assertEqual(best["priority"].model_name, "LogisticRegression")

    def test_postgres_concurrent_get_or_create_and_outer_tx_preservation(self):
        if not check_db_connection(engine):
            self.skipTest("Live PostgreSQL 16 unreachable in current environment.")

        unique_tag = uuid4().hex[:10]
        race_email = f"pg_conc_{unique_tag}@test.local"
        outer_email_1 = f"pg_outer1_{unique_tag}@test.local"
        outer_email_2 = f"pg_outer2_{unique_tag}@test.local"
        created_ids_to_cleanup: set[int] = set()

        try:
            # 1. Verify true multi-threaded concurrent duplicate-email handling on PostgreSQL 16
            barrier = threading.Barrier(4)

            def worker(idx: int) -> tuple[int, bool]:
                with SessionLocal() as db:
                    barrier.wait(timeout=5)
                    cust, created = self.customers.get_or_create(
                        db, name=f"Worker {idx}", email=race_email
                    )
                    db.commit()
                    return cust.id, created

            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(worker, range(4)))

            returned_ids = {cid for cid, _ in results}
            created_flags = [flag for _, flag in results]
            created_ids_to_cleanup.update(returned_ids)

            self.assertEqual(len(returned_ids), 1)
            self.assertEqual(created_flags.count(True), 1)
            self.assertEqual(created_flags.count(False), 3)

            # 2. Verify savepoint recovery preserves outer transaction in PostgreSQL 16
            with SessionLocal() as db_outer:
                c1 = self.customers.create(db_outer, name="PG Outer 1", email=outer_email_1)

                real_lookup = self.customers.get_by_email
                probe_count = {"n": 0}

                def stale_first_lookup(session, email):
                    probe_count["n"] += 1
                    if probe_count["n"] == 1:
                        return None
                    return real_lookup(session, email)

                with patch.object(self.customers, "get_by_email", side_effect=stale_first_lookup):
                    recovered, created_flag = self.customers.get_or_create(
                        db_outer, name="PG Dup", email=race_email
                    )

                c2 = self.customers.create(db_outer, name="PG Outer 2", email=outer_email_2)
                db_outer.commit()
                created_ids_to_cleanup.update({c1.id, recovered.id, c2.id})

                self.assertFalse(created_flag)
                self.assertEqual(recovered.id, next(iter(returned_ids)))
        finally:
            if created_ids_to_cleanup:
                with SessionLocal() as cleanup_db:
                    cleanup_db.execute(
                        delete(Customer).where(Customer.id.in_(created_ids_to_cleanup))
                    )
                    cleanup_db.commit()


if __name__ == "__main__":
    unittest.main(verbosity=2)
