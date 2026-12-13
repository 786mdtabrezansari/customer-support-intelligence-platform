"""Unit tests for src/database/models.py (Phase 5 Step 5.3)."""

import ast
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest

from sqlalchemy import Integer, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.schema import CreateTable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database.models import (
    Customer,
    MessageSenderType,
    ModelEvaluation,
    Ticket,
    TicketEvent,
    TicketEventType,
    TicketMessage,
    TicketStatus,
)
from src.database.session import Base, create_db_engine


class TestDatabaseModels(unittest.TestCase):
    def setUp(self):
        self.engine = create_db_engine("sqlite:///:memory:")
        Base.metadata.create_all(bind=self.engine)
        self.Session = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )

    def tearDown(self):
        self.engine.dispose()

    def _create_sample_ticket(self, db: Session, email: str = "rahul@example.com") -> tuple[Customer, Ticket]:
        now = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        customer = Customer(name="Rahul Kumar", email=email, phone="+91-9876543210")
        db.add(customer)
        db.flush()

        ticket = Ticket(
            ticket_number=f"TMP-{customer.id}",
            customer_id=customer.id,
            subject="Charged twice",
            description="Charged twice for my order.",
            predicted_category="PAYMENT",
            predicted_priority="LOW",
            priority="CRITICAL",
            priority_override="CRITICAL",
            department="PAYMENTS",
            category_confidence=0.9123,
            priority_confidence=0.6150,
            requires_human_review=True,
            status=TicketStatus.OPEN.value,
            sla_status="ON_TRACK",
            response_sla_status="ON_TRACK",
            resolution_sla_status="ON_TRACK",
            sla_response_deadline=now + timedelta(hours=1),
            sla_resolution_deadline=now + timedelta(hours=4),
        )
        db.add(ticket)
        db.flush()
        ticket.ticket_number = f"CS-{10000 + ticket.id}"
        return customer, ticket

    def test_schema_metadata_integer_pks_no_sentiment_and_postgres_jsonb(self):
        expected_tables = {"customers", "tickets", "ticket_messages", "ticket_events", "model_evaluations"}
        self.assertEqual(set(Base.metadata.tables.keys()), expected_tables)

        for table_name in expected_tables:
            table = Base.metadata.tables[table_name]
            pk_cols = list(table.primary_key.columns)
            self.assertEqual(len(pk_cols), 1)
            self.assertEqual(pk_cols[0].name, "id")
            self.assertIsInstance(pk_cols[0].type, Integer)

        ticket_cols = set(Base.metadata.tables["tickets"].columns.keys())
        self.assertNotIn("predicted_sentiment", ticket_cols)
        self.assertTrue(
            {
                "predicted_priority",
                "priority",
                "priority_override",
                "category_confidence",
                "priority_confidence",
                "requires_human_review",
                "response_sla_status",
                "resolution_sla_status",
            }.issubset(ticket_cols)
        )

        # Verify PostgreSQL dialect compiles ModelEvaluation.confusion_matrix to JSONB
        pg_ddl = str(CreateTable(ModelEvaluation.__table__).compile(dialect=postgresql.dialect()))
        self.assertIn("JSONB", pg_ddl.upper())

    def test_models_do_not_depend_on_routing_service(self):
        models_source = (ROOT / "src" / "database" / "models.py").read_text(encoding="utf-8")
        tree = ast.parse(models_source)
        imported_modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.append(node.module)
            elif isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
        self.assertFalse(any("routing_service" in mod or mod.startswith("src.services") for mod in imported_modules))

    def test_relationships_id_ticket_number_and_float_fields(self):
        with self.Session() as db:
            customer, ticket = self._create_sample_ticket(db)
            db.add(
                TicketMessage(
                    ticket_id=ticket.id,
                    sender_type=MessageSenderType.CUSTOMER.value,
                    message_body="Please reverse the second payment.",
                )
            )
            db.add(
                TicketEvent(
                    ticket_id=ticket.id,
                    event_type=TicketEventType.TICKET_CREATED.value,
                    new_value=TicketStatus.OPEN.value,
                    triggered_by="SYSTEM",
                    notes="Initial ML triage with supervisor override.",
                )
            )
            db.commit()

            fetched = db.scalar(select(Ticket).where(Ticket.ticket_number == f"CS-{10000 + ticket.id}"))
            self.assertIsNotNone(fetched)
            self.assertEqual(fetched.customer.id, customer.id)
            self.assertEqual(fetched.predicted_priority, "LOW")
            self.assertEqual(fetched.priority, "CRITICAL")
            self.assertEqual(fetched.priority_override, "CRITICAL")
            self.assertIsInstance(fetched.category_confidence, float)
            self.assertIsInstance(fetched.priority_confidence, float)
            self.assertAlmostEqual(fetched.category_confidence, 0.9123, places=4)
            self.assertAlmostEqual(fetched.priority_confidence, 0.6150, places=4)
            self.assertEqual(len(fetched.messages), 1)
            self.assertEqual(len(fetched.events), 1)

    def test_audit_history_and_customer_protected_from_cascade_delete(self):
        with self.Session() as db:
            customer, ticket = self._create_sample_ticket(db)
            db.add(
                TicketEvent(
                    ticket_id=ticket.id,
                    event_type=TicketEventType.TICKET_CREATED.value,
                    new_value="OPEN",
                    triggered_by="SYSTEM",
                )
            )
            db.commit()
            ticket_id = ticket.id
            customer_id = customer.id

        # Attempting to delete a Ticket with TicketEvent rows must be blocked by RESTRICT
        with self.Session() as db:
            t = db.get(Ticket, ticket_id)
            db.delete(t)
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()
            self.assertEqual(len(db.scalars(select(TicketEvent)).all()), 1)

        # Attempting to delete a Customer with existing Tickets must be blocked by RESTRICT
        with self.Session() as db:
            c = db.get(Customer, customer_id)
            db.delete(c)
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()
            self.assertIsNotNone(db.get(Ticket, ticket_id))

    def test_check_constraints_and_model_evaluation_rules(self):
        with self.Session() as db:
            # Valid category & priority ModelEvaluation records
            db.add(
                ModelEvaluation(
                    task_name="category",
                    model_name="LogisticRegression",
                    accuracy=1.0,
                    precision_macro=1.0,
                    recall_macro=1.0,
                    f1_macro=1.0,
                    confusion_matrix=[[10, 0], [0, 10]],
                    is_best_model=True,
                )
            )
            db.commit()

            # Duplicate (task_name, model_name) must fail
            db.add(
                ModelEvaluation(
                    task_name="category",
                    model_name="LogisticRegression",
                    accuracy=0.95,
                    precision_macro=0.95,
                    recall_macro=0.95,
                    f1_macro=0.95,
                    confusion_matrix=[[9, 1], [0, 10]],
                    is_best_model=False,
                )
            )
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()

            # Sentiment task must be rejected by CheckConstraint
            db.add(
                ModelEvaluation(
                    task_name="sentiment",
                    model_name="LogisticRegression",
                    accuracy=0.9,
                    precision_macro=0.9,
                    recall_macro=0.9,
                    f1_macro=0.9,
                    confusion_matrix=[[5, 0], [0, 5]],
                )
            )
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()

        # Invalid confidence or SLA deadline order must fail CheckConstraint
        with self.Session() as db:
            customer, ticket = self._create_sample_ticket(db, email="bad@example.com")
            ticket.category_confidence = 1.25
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()


if __name__ == "__main__":
    unittest.main(verbosity=2)
