"""Live PostgreSQL 16 + FastAPI E2E integration tests (Step 6.5.1, non-destructive cleanup)."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.main import create_app
from src.core.config import Settings, settings
from src.database.models import Customer, ModelEvaluation, Ticket, TicketEvent, TicketMessage
from src.database.session import SessionLocal, check_db_connection, engine
from src.services.llm_service import CACHED_DRAFT_MODEL, TEMPLATE_FALLBACK_MODEL


class PostgresAPIE2ETestCase(unittest.TestCase):
    """
    Exercises the real FastAPI app wired directly to PostgreSQL 16 via real get_db()
    and SessionLocal (zero SQLite override). Uses baseline-delta assertions and
    strict FK-safe tracked-ID cleanup so pre-existing records and model_evaluations
    are never altered.
    """

    AGENT_KEY = "pg-e2e-agent-key-1111"
    SUPERVISOR_KEY = "pg-e2e-supervisor-key-2222"

    def _snapshot_counts(self) -> dict[str, int]:
        with engine.connect() as conn:
            return {
                "customers": int(conn.scalar(select(func.count(Customer.id))) or 0),
                "tickets": int(conn.scalar(select(func.count(Ticket.id))) or 0),
                "messages": int(conn.scalar(select(func.count(TicketMessage.id))) or 0),
                "events": int(conn.scalar(select(func.count(TicketEvent.id))) or 0),
                "model_evaluations": int(
                    conn.scalar(select(func.count(ModelEvaluation.id))) or 0
                ),
            }

    def test_live_postgres_fastapi_lifecycle_benchmarks_and_rollback(self):
        if not check_db_connection(engine):
            self.skipTest("Live PostgreSQL 16 unreachable in current environment.")

        before = self._snapshot_counts()
        run_id = uuid4().hex[:10]
        test_email = f"pg_api_e2e_{run_id}@test.local"
        rollback_email = f"pg_api_rb_{run_id}@test.local"

        created_ticket_ids: list[int] = []
        created_customer_ids: set[int] = set()

        test_settings = Settings(
            _env_file=None,
            DATABASE_URL=settings.DATABASE_URL,
            AGENT_API_KEY=self.AGENT_KEY,
            SUPERVISOR_API_KEY=self.SUPERVISOR_KEY,
            OPENAI_API_KEY=None,
        )
        app = create_app(app_settings=test_settings)
        agent_h = {"X-API-Key": self.AGENT_KEY}
        sup_h = {"X-API-Key": self.SUPERVISOR_KEY}

        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                # 1. /health reports live PostgreSQL & warmed ML models
                health_res = client.get("/health")
                self.assertEqual(health_res.status_code, 200)
                self.assertEqual(health_res.json()["status"], "ok")
                self.assertTrue(health_res.json()["database_connected"])
                self.assertTrue(health_res.json()["models_loaded"])

                # 2. Seeded JSONB ModelEvaluation benchmarks readable via real PostgreSQL Session
                bench_res = client.get("/api/v1/ml/benchmarks", headers=agent_h)
                self.assertEqual(bench_res.status_code, 200)
                bench = bench_res.json()
                self.assertEqual(len(bench["category_models"]), 4)
                self.assertEqual(len(bench["priority_models"]), 4)
                self.assertIn("category", bench["best_models"])

                # 3. Create two tickets for same UUID-tagged email (verifies SAVEPOINT & real get_db commit)
                c1_res = client.post(
                    "/api/v1/tickets",
                    json={
                        "customer_name": "PG API User",
                        "customer_email": test_email,
                        "subject": "Charged twice ORD-88123",
                        "description": "I was charged ₹2,499 twice on my Visa card for ORD-88123.",
                        "channel": "WEB",
                    },
                )
                self.assertEqual(c1_res.status_code, 201)
                t1 = c1_res.json()
                created_ticket_ids.append(int(t1["id"]))
                created_customer_ids.add(int(t1["customer_id"]))
                self.assertLess(t1["inference_latency_ms"], 50.0)

                c2_res = client.post(
                    "/api/v1/tickets",
                    json={
                        "customer_name": "PG API User",
                        "customer_email": test_email,
                        "subject": "Order delivery delayed",
                        "description": "My parcel ORD-77123 has not moved in 4 days.",
                        "channel": "EMAIL",
                    },
                )
                self.assertEqual(c2_res.status_code, 201)
                t2 = c2_res.json()
                created_ticket_ids.append(int(t2["id"]))
                self.assertEqual(t2["customer_id"], t1["customer_id"])

                # 4. Full lifecycle on t1 across independent HTTP requests (assign -> priority -> reply -> summarize -> resolve -> close)
                t_num = t1["ticket_number"]
                self.assertEqual(
                    client.post(
                        f"/api/v1/tickets/{t_num}/assign",
                        json={"agent_name": "PG_Agent_1"},
                        headers=sup_h,
                    ).status_code,
                    200,
                )
                self.assertEqual(
                    client.patch(
                        f"/api/v1/tickets/{t_num}/priority",
                        json={"new_priority": "CRITICAL", "reason": "Verified duplicate charge"},
                        headers=sup_h,
                    ).status_code,
                    200,
                )
                reply_res = client.post(
                    f"/api/v1/tickets/{t_num}/reply",
                    json={"message_body": "Investigating duplicate card settlement."},
                    headers=agent_h,
                )
                self.assertEqual(reply_res.status_code, 200)
                self.assertTrue(reply_res.json()["response_sla_frozen"])

                # Fallback LLM summary persisted + cached hit on second call
                sum_1 = client.post(
                    f"/api/v1/tickets/{t_num}/summarize",
                    json={"force_regenerate": False},
                    headers=agent_h,
                )
                self.assertEqual(sum_1.status_code, 200)
                self.assertEqual(sum_1.json()["source"], "fallback")
                self.assertEqual(sum_1.json()["model_used"], TEMPLATE_FALLBACK_MODEL)

                sum_2 = client.post(
                    f"/api/v1/tickets/{t_num}/summarize",
                    json={"force_regenerate": False},
                    headers=agent_h,
                )
                self.assertEqual(sum_2.status_code, 200)
                self.assertEqual(sum_2.json()["source"], "cached")
                self.assertEqual(sum_2.json()["model_used"], CACHED_DRAFT_MODEL)

                resolve_res = client.post(
                    f"/api/v1/tickets/{t_num}/resolve",
                    json={"resolution_note": "Reversed duplicate charge."},
                    headers=agent_h,
                )
                self.assertEqual(resolve_res.status_code, 200)
                self.assertTrue(resolve_res.json()["resolution_sla_frozen"])

                close_res = client.post(
                    f"/api/v1/tickets/{t_num}/close",
                    json={"notes": "Confirmed closed."},
                    headers=agent_h,
                )
                self.assertEqual(close_res.status_code, 200)
                self.assertEqual(close_res.json()["status"], "CLOSED")

                # 4b. Customer Ticket Status Lookup against real PostgreSQL 16 (sanitized + uniform 404)
                cust_ok = client.post(
                    "/api/v1/tickets/status",
                    json={"ticket_number": t_num, "customer_email": test_email.upper()},
                )
                self.assertEqual(cust_ok.status_code, 200)
                cust_body = cust_ok.json()
                self.assertEqual(cust_body["ticket_number"], t_num)
                self.assertEqual(cust_body["status"], "CLOSED")
                self.assertNotIn("llm_summary", cust_body)
                self.assertNotIn("events", cust_body)
                self.assertNotIn("assigned_to", cust_body)

                cust_wrong = client.post(
                    "/api/v1/tickets/status",
                    json={"ticket_number": t_num, "customer_email": f"wrong_{run_id}@test.local"},
                )
                cust_missing = client.post(
                    "/api/v1/tickets/status",
                    json={"ticket_number": "CS-999999", "customer_email": test_email},
                )
                self.assertEqual(cust_wrong.status_code, 404)
                self.assertEqual(cust_missing.status_code, 404)
                self.assertEqual(cust_wrong.json(), cust_missing.json())

                # 5. Analytics reflects both test tickets and detailed MTTR breakdowns
                analytics_res = client.get("/api/v1/analytics/summary", headers=agent_h)
                self.assertEqual(analytics_res.status_code, 200)
                analytics_body = analytics_res.json()
                self.assertGreaterEqual(analytics_body["total_tickets"], before["tickets"] + 2)
                self.assertIsNotNone(analytics_body["mttr_hours"])
                self.assertIn("PAYMENT", analytics_body["mttr_by_category"])
                self.assertIn("PAYMENTS", analytics_body["mttr_by_department"])

                # 6. Verify real get_db() rolls back PostgreSQL writes on mid-request failure
                with patch(
                    "src.services.ticket_service.TicketService._finalize_and_serialize",
                    side_effect=RuntimeError("Simulated PG E2E post-flush failure"),
                ):
                    rb_res = client.post(
                        "/api/v1/tickets",
                        json={
                            "customer_name": "PG Rollback User",
                            "customer_email": rollback_email,
                            "subject": "Charged twice ORD-99911",
                            "description": "Double debit on Visa card ORD-99911.",
                        },
                    )
                    self.assertEqual(rb_res.status_code, 500)
        finally:
            # Strict FK-safe cleanup of tracked test IDs only (TicketEvent -> TicketMessage -> Ticket -> Customer)
            with SessionLocal() as cleanup_db:
                if created_ticket_ids:
                    cleanup_db.execute(
                        delete(TicketEvent).where(TicketEvent.ticket_id.in_(created_ticket_ids))
                    )
                    cleanup_db.execute(
                        delete(TicketMessage).where(TicketMessage.ticket_id.in_(created_ticket_ids))
                    )
                    cleanup_db.execute(delete(Ticket).where(Ticket.id.in_(created_ticket_ids)))
                if created_customer_ids:
                    cleanup_db.execute(
                        delete(Customer).where(
                            Customer.id.in_(created_customer_ids),
                            Customer.email == test_email,
                        )
                    )
                cleanup_db.commit()

        after = self._snapshot_counts()
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
