"""FastAPI integration tests covering health, tickets, ML, LLM, analytics, and errors."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
from sqlalchemy import event, func, select
from sqlalchemy.orm import Session, sessionmaker

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.dependencies import (
    SlidingWindowRateLimiter,
    get_customer_status_rate_limiter,
    get_llm_service_dep,
    get_prediction_service_dep,
)
from src.api.main import create_app
from src.core.config import Settings
from src.database.models import Customer, Ticket
from src.database.seed import seed_model_evaluations
from src.database.session import Base, create_db_engine, get_db
from src.services.llm_service import CACHED_DRAFT_MODEL, LLMService
from src.services.prediction_service import PredictionService, get_prediction_service


class APIRoutesIntegrationTestCase(unittest.TestCase):
    """End-to-end FastAPI route integration tests using TestClient + SQLite."""

    AGENT_KEY = "route-agent-key-1234"
    SUPERVISOR_KEY = "route-supervisor-key-5678"

    def _setup_app(self, *, http_client=None, openai_key=None, db_ok=True):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        db_path = Path(tmp_dir.name) / "api_routes.db"
        eng = create_db_engine(f"sqlite:///{db_path.as_posix()}")

        @event.listens_for(eng, "connect")
        def _sqlite_connect(dbapi_connection, _connection_record):
            dbapi_connection.isolation_level = None

        @event.listens_for(eng, "begin")
        def _sqlite_begin(conn):
            conn.exec_driver_sql("BEGIN")

        self.addCleanup(eng.dispose)
        Base.metadata.create_all(bind=eng)
        TestSession = sessionmaker(
            bind=eng,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )

        # Pre-seed ML benchmark rows for /ml/benchmarks tests
        with TestSession() as seed_db:
            seed_model_evaluations(seed_db)
            seed_db.commit()

        test_settings = Settings(
            _env_file=None,
            DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
            AGENT_API_KEY=self.AGENT_KEY,
            SUPERVISOR_API_KEY=self.SUPERVISOR_KEY,
            OPENAI_API_KEY=openai_key,
        )
        predictor = get_prediction_service()
        predictor.load_models()

        app = create_app(app_settings=test_settings)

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
        app.dependency_overrides[get_prediction_service_dep] = lambda: predictor
        app.dependency_overrides[get_llm_service_dep] = lambda: LLMService(
            api_key=openai_key,
            model=test_settings.OPENAI_MODEL,
            timeout=test_settings.API_TIMEOUT,
            approaching_sla_ratio=test_settings.APPROACHING_SLA_RATIO,
            http_client=http_client,
        )
        return app, TestSession, predictor, db_ok

    def test_health_ok_and_degraded_states(self):
        app, _, predictor, _ = self._setup_app()
        with patch("src.api.main.get_prediction_service", return_value=predictor), patch(
            "src.api.main.check_db_connection", return_value=True
        ), patch("src.api.routes.health.check_db_connection", return_value=True):
            with TestClient(app) as client:
                ok_res = client.get("/health")
                self.assertEqual(ok_res.status_code, 200)
                ok_body = ok_res.json()
                self.assertEqual(ok_body["status"], "ok")
                self.assertTrue(ok_body["database_connected"])
                self.assertTrue(ok_body["models_loaded"])

        with patch("src.api.main.get_prediction_service", return_value=predictor), patch(
            "src.api.main.check_db_connection", return_value=False
        ), patch("src.api.routes.health.check_db_connection", return_value=False):
            with TestClient(app) as client:
                deg_res = client.get("/health")
                self.assertEqual(deg_res.status_code, 200)
                deg_body = deg_res.json()
                self.assertEqual(deg_body["status"], "degraded")
                self.assertFalse(deg_body["database_connected"])

    def test_full_ticket_lifecycle_ml_llm_benchmarks_and_analytics(self):
        llm_calls = 0

        def openai_handler(request: httpx.Request) -> httpx.Response:
            nonlocal llm_calls
            llm_calls += 1
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "summary": (
                                            f"Customer charged twice on ORD-88123 (draft {llm_calls}). "
                                            "Requests urgent reversal."
                                        ),
                                        "suggested_action": "Verify gateway capture logs and issue refund.",
                                        "suggested_reply": (
                                            f"Dear Priya Sharma, we are reviewing ORD-88123 (draft {llm_calls}) "
                                            "and will update you promptly."
                                        ),
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        mock_client = httpx.Client(transport=httpx.MockTransport(openai_handler))
        self.addCleanup(mock_client.close)

        app, _, predictor, _ = self._setup_app(
            http_client=mock_client,
            openai_key="sk-test-route-secret",
        )
        sup_h = {"X-API-Key": self.SUPERVISOR_KEY}
        agent_h = {"X-API-Key": self.AGENT_KEY}

        with patch("src.api.main.get_prediction_service", return_value=predictor), patch(
            "src.api.main.check_db_connection", return_value=True
        ), patch("src.api.routes.health.check_db_connection", return_value=True):
            with TestClient(app) as client:
                # 1. OpenAPI docs available with security scheme & routes
                openapi = client.get("/openapi.json")
                self.assertEqual(openapi.status_code, 200)
                openapi_json = openapi.json()
                self.assertIn("/api/v1/tickets", openapi_json["paths"])
                self.assertIn("/health", openapi_json["paths"])
                self.assertIn("APIKeyHeader", openapi_json["components"]["securitySchemes"])

                # 2. Standalone ML prediction (NFR-1 < 50ms) + 422 punctuation guard
                ml_res = client.post(
                    "/api/v1/ml/predict",
                    json={
                        "subject": "Double charge ORD-88123",
                        "description": "I was charged ₹2,499 twice on my Visa card.",
                    },
                    headers=agent_h,
                )
                self.assertEqual(ml_res.status_code, 200)
                ml_body = ml_res.json()
                self.assertEqual(ml_body["predicted_category"], "PAYMENT")
                self.assertLess(ml_body["latency_ms"], 50.0)
                self.assertNotIn("predicted_sentiment", ml_body)

                bad_ml = client.post(
                    "/api/v1/ml/predict",
                    json={"text": "!!! ??? ---"},
                    headers=agent_h,
                )
                self.assertEqual(bad_ml.status_code, 422)

                # 3. ML Benchmarks endpoint
                bench_res = client.get("/api/v1/ml/benchmarks", headers=agent_h)
                self.assertEqual(bench_res.status_code, 200)
                bench = bench_res.json()
                self.assertEqual(len(bench["category_models"]), 4)
                self.assertEqual(len(bench["priority_models"]), 4)
                self.assertIn("category", bench["best_models"])
                self.assertIn("priority", bench["best_models"])

                # 4. Create ticket via public intake
                create_res = client.post(
                    "/api/v1/tickets",
                    json={
                        "customer_name": "Priya Sharma",
                        "customer_email": "priya@example.com",
                        "subject": "Double charge ORD-88123",
                        "description": "I was charged ₹2,499 twice on my Visa card for ORD-88123.",
                        "channel": "web",
                    },
                )
                self.assertEqual(create_res.status_code, 201)
                created = create_res.json()
                ticket_no = created["ticket_number"]
                self.assertTrue(ticket_no.startswith("CS-"))
                self.assertEqual(created["status"], "OPEN")
                self.assertEqual(created["department"], "PAYMENTS")

                # 5. List & filter tickets via Query(TicketFilterParams)
                list_res = client.get(
                    "/api/v1/tickets",
                    params={"status": " open ", "search": ticket_no, "limit": 10, "offset": 0},
                    headers=agent_h,
                )
                self.assertEqual(list_res.status_code, 200)
                self.assertEqual(list_res.json()["total"], 1)

                # 6. Get detail + 404 check
                detail_res = client.get(f"/api/v1/tickets/{ticket_no}", headers=agent_h)
                self.assertEqual(detail_res.status_code, 200)
                self.assertEqual(
                    client.get("/api/v1/tickets/CS-99999", headers=agent_h).status_code,
                    404,
                )

                # 7. Assign -> Priority override -> Reply (freezes Response SLA) -> Escalate
                assign_res = client.post(
                    f"/api/v1/tickets/{ticket_no}/assign",
                    json={"agent_name": "Agent_Priya", "notes": "Assigned for billing check"},
                    headers=sup_h,
                )
                self.assertEqual(assign_res.status_code, 200)
                self.assertEqual(assign_res.json()["status"], "ASSIGNED")

                prio_res = client.patch(
                    f"/api/v1/tickets/{ticket_no}/priority",
                    json={"new_priority": "CRITICAL", "reason": "Duplicate card charge"},
                    headers=sup_h,
                )
                self.assertEqual(prio_res.status_code, 200)
                self.assertEqual(prio_res.json()["priority"], "CRITICAL")

                reply_res = client.post(
                    f"/api/v1/tickets/{ticket_no}/reply",
                    json={"message_body": "We are verifying your settlement now."},
                    headers=agent_h,
                )
                self.assertEqual(reply_res.status_code, 200)
                self.assertEqual(reply_res.json()["status"], "IN_PROGRESS")
                self.assertTrue(reply_res.json()["response_sla_frozen"])
                self.assertIsNotNone(reply_res.json()["first_responded_at"])

                escalate_res = client.post(
                    f"/api/v1/tickets/{ticket_no}/escalate",
                    json={"reason": "High financial impact requires Tier-2 payments team"},
                    headers=agent_h,
                )
                self.assertEqual(escalate_res.status_code, 200)
                self.assertEqual(escalate_res.json()["status"], "ESCALATED")

                # 8. LLM Summarize: first call (llm) -> cached call (cached) -> force_regenerate (llm)
                sum_1 = client.post(
                    f"/api/v1/tickets/{ticket_no}/summarize",
                    json={"force_regenerate": False},
                    headers=agent_h,
                )
                self.assertEqual(sum_1.status_code, 200)
                self.assertEqual(sum_1.json()["source"], "llm")
                self.assertEqual(sum_1.json()["sla_target_hours"], 4)
                self.assertIn("Response SLA: 1h", sum_1.json()["urgency_banner"])
                self.assertIn("Resolution SLA: 4h", sum_1.json()["urgency_banner"])
                self.assertEqual(llm_calls, 1)

                sum_cached = client.post(
                    f"/api/v1/tickets/{ticket_no}/summarize",
                    json={"force_regenerate": False},
                    headers=agent_h,
                )
                self.assertEqual(sum_cached.status_code, 200)
                self.assertEqual(sum_cached.json()["source"], "cached")
                self.assertEqual(sum_cached.json()["model_used"], CACHED_DRAFT_MODEL)
                self.assertEqual(llm_calls, 1)

                sum_regen = client.post(
                    f"/api/v1/tickets/{ticket_no}/summarize",
                    json={"force_regenerate": True},
                    headers=agent_h,
                )
                self.assertEqual(sum_regen.status_code, 200)
                self.assertEqual(sum_regen.json()["source"], "llm")
                self.assertEqual(llm_calls, 2)

                # 9. Cannot close before resolve (409), resolve -> cannot reply after resolve (409) -> close (200)
                self.assertEqual(
                    client.post(
                        f"/api/v1/tickets/{ticket_no}/close",
                        json={"notes": "Too early"},
                        headers=agent_h,
                    ).status_code,
                    409,
                )
                resolve_res = client.post(
                    f"/api/v1/tickets/{ticket_no}/resolve",
                    json={"resolution_note": "Duplicate charge reversed."},
                    headers=agent_h,
                )
                self.assertEqual(resolve_res.status_code, 200)
                self.assertEqual(resolve_res.json()["status"], "RESOLVED")
                self.assertTrue(resolve_res.json()["resolution_sla_frozen"])

                self.assertEqual(
                    client.post(
                        f"/api/v1/tickets/{ticket_no}/reply",
                        json={"message_body": "Follow-up after resolution"},
                        headers=agent_h,
                    ).status_code,
                    409,
                )
                self.assertEqual(
                    client.post(
                        f"/api/v1/tickets/{ticket_no}/escalate",
                        json={"reason": "Late escalate after resolve"},
                        headers=agent_h,
                    ).status_code,
                    409,
                )
                close_res = client.post(
                    f"/api/v1/tickets/{ticket_no}/close",
                    json={"notes": "Customer confirmed receipt."},
                    headers=agent_h,
                )
                self.assertEqual(close_res.status_code, 200)
                self.assertEqual(close_res.json()["status"], "CLOSED")

                # 10. Analytics summary (overall + by_category + by_department MTTR)
                analytics_res = client.get("/api/v1/analytics/summary", headers=agent_h)
                self.assertEqual(analytics_res.status_code, 200)
                analytics = analytics_res.json()
                self.assertEqual(analytics["total_tickets"], 1)
                self.assertEqual(analytics["open_tickets"], 0)
                self.assertIsNotNone(analytics["mttr_hours"])
                self.assertEqual(
                    analytics["mttr_by_category"],
                    {"PAYMENT": analytics["mttr_hours"]},
                )
                self.assertEqual(
                    analytics["mttr_by_department"],
                    {"PAYMENTS": analytics["mttr_hours"]},
                )
                self.assertNotIn("by_sentiment", analytics)

    def test_unexpected_value_error_returns_500_not_422(self):
        app, _, predictor, _ = self._setup_app()
        agent_h = {"X-API-Key": self.AGENT_KEY}

        with patch.object(
            predictor,
            "predict_and_route",
            side_effect=ValueError("Unexpected internal failure"),
        ):
            with patch("src.api.main.get_prediction_service", return_value=predictor), patch(
                "src.api.main.check_db_connection", return_value=True
            ):
                with TestClient(app, raise_server_exceptions=False) as client:
                    res = client.post(
                        "/api/v1/ml/predict",
                        json={"text": "Charged twice on my card"},
                        headers=agent_h,
                    )
                    self.assertEqual(res.status_code, 500)

    def test_get_db_rolls_back_on_unhandled_failure_with_commit_false(self):
        app, TestSession, predictor, _ = self._setup_app()
        with patch("src.api.main.get_prediction_service", return_value=predictor), patch(
            "src.api.main.check_db_connection", return_value=True
        ):
            with patch(
                "src.services.ticket_service.TicketService._finalize_and_serialize",
                side_effect=RuntimeError("Simulated failure after DB flush"),
            ):
                with TestClient(app, raise_server_exceptions=False) as client:
                    res = client.post(
                        "/api/v1/tickets",
                        json={
                            "customer_name": "Rollback Tester",
                            "customer_email": "rollback_api@example.com",
                            "subject": "Double charge ORD-99100",
                            "description": "I was charged twice for order ORD-99100.",
                        },
                    )
                    self.assertEqual(res.status_code, 500)

        with TestSession() as verify_db:
            self.assertEqual(verify_db.scalar(select(func.count(Ticket.id))), 0)
            self.assertEqual(verify_db.scalar(select(func.count(Customer.id))), 0)

    def test_cors_preflight_and_invalid_query_filter_bounds(self):
        app, _, predictor, _ = self._setup_app()
        agent_h = {"X-API-Key": self.AGENT_KEY}
        with patch("src.api.main.get_prediction_service", return_value=predictor), patch(
            "src.api.main.check_db_connection", return_value=True
        ):
            with TestClient(app) as client:
                allowed = client.options(
                    "/api/v1/tickets",
                    headers={
                        "Origin": "http://localhost:8501",
                        "Access-Control-Request-Method": "GET",
                    },
                )
                self.assertEqual(allowed.status_code, 200)
                self.assertEqual(
                    allowed.headers.get("access-control-allow-origin"),
                    "http://localhost:8501",
                )

                disallowed = client.options(
                    "/api/v1/tickets",
                    headers={
                        "Origin": "https://evil.example.com",
                        "Access-Control-Request-Method": "GET",
                    },
                )
                self.assertIsNone(disallowed.headers.get("access-control-allow-origin"))

                for bad_params in [
                    {"limit": 0},
                    {"limit": 201},
                    {"offset": -1},
                    {"customer_id": 0},
                    {"status": "NOT_A_STATUS"},
                    {"unexpected_filter": "abc"},
                ]:
                    with self.subTest(bad_params=bad_params):
                        bad_res = client.get("/api/v1/tickets", params=bad_params, headers=agent_h)
                        self.assertEqual(bad_res.status_code, 422)

    def test_lifespan_startup_failure_reports_degraded_health(self):
        app, _, _, _ = self._setup_app()
        broken_predictor = PredictionService()
        app.dependency_overrides[get_prediction_service_dep] = lambda: broken_predictor

        with patch.object(
            broken_predictor,
            "load_models",
            side_effect=RuntimeError("Missing model artifacts"),
        ), patch("src.api.main.get_prediction_service", return_value=broken_predictor), patch(
            "src.api.main.check_db_connection", return_value=True
        ), patch("src.api.routes.health.check_db_connection", return_value=True):
            with TestClient(app) as client:
                res = client.get("/health")
                self.assertEqual(res.status_code, 200)
                body = res.json()
                self.assertEqual(body["status"], "degraded")
                self.assertTrue(body["database_connected"])
                self.assertFalse(body["models_loaded"])

    def test_customer_ticket_status_lookup_sanitization_uniform_404_and_rate_limit(self):
        app, _, predictor, _ = self._setup_app()
        sup_h = {"X-API-Key": self.SUPERVISOR_KEY}
        agent_h = {"X-API-Key": self.AGENT_KEY}
        fake_clock = {"t": 100.0}
        limiter = SlidingWindowRateLimiter(
            max_requests=3,
            window_seconds=60.0,
            time_fn=lambda: fake_clock["t"],
        )
        app.dependency_overrides[get_customer_status_rate_limiter] = lambda: limiter

        with patch("src.api.main.get_prediction_service", return_value=predictor), patch(
            "src.api.main.check_db_connection", return_value=True
        ):
            with TestClient(app) as client:
                # Create ticket, assign, post agent reply, and generate internal LLM summary
                created = client.post(
                    "/api/v1/tickets",
                    json={
                        "customer_name": "Priya Sharma",
                        "customer_email": "priya@example.com",
                        "customer_phone": "+91-9876543210",
                        "subject": "Double charge ORD-88123",
                        "description": "Charged twice on my Visa card for ORD-88123.",
                    },
                ).json()
                t_num = created["ticket_number"]
                client.post(
                    f"/api/v1/tickets/{t_num}/assign",
                    json={"agent_name": "Agent_Internal", "notes": "Internal triage note"},
                    headers=sup_h,
                )
                client.post(
                    f"/api/v1/tickets/{t_num}/reply",
                    json={"message_body": "Public agent reply: checking your charge."},
                    headers=agent_h,
                )
                client.post(
                    f"/api/v1/tickets/{t_num}/summarize",
                    json={"force_regenerate": False},
                    headers=agent_h,
                )

                # 1. Valid public customer lookup (no API key required)
                ok_res = client.post(
                    "/api/v1/tickets/status",
                    json={"ticket_number": t_num.lower(), "customer_email": " PRIYA@EXAMPLE.COM "},
                )
                self.assertEqual(ok_res.status_code, 200)
                body = ok_res.json()
                self.assertEqual(body["ticket_number"], t_num)
                self.assertEqual(body["status"], "IN_PROGRESS")
                self.assertEqual(len(body["messages"]), 2)
                self.assertEqual(
                    [m["sender_type"] for m in body["messages"]],
                    ["CUSTOMER", "AGENT"],
                )
                self.assertNotIn("Internal triage note", ok_res.text)
                self.assertNotIn("Agent_Internal", ok_res.text)
                self.assertNotIn("+91-9876543210", ok_res.text)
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
                ):
                    self.assertNotIn(forbidden, body)

                # 2. Wrong email vs non-existent ticket return identical 404 detail
                wrong_email_res = client.post(
                    "/api/v1/tickets/status",
                    json={"ticket_number": t_num, "customer_email": "other@example.com"},
                )
                missing_res = client.post(
                    "/api/v1/tickets/status",
                    json={"ticket_number": "CS-99999", "customer_email": "priya@example.com"},
                )
                self.assertEqual(wrong_email_res.status_code, 404)
                self.assertEqual(missing_res.status_code, 404)
                self.assertEqual(wrong_email_res.json(), missing_res.json())

                # 3. 4th request inside 60s window triggers HTTP 429 with Retry-After
                # (validation errors after rate limit still count; 3 requests already used above)
                limited_res = client.post(
                    "/api/v1/tickets/status",
                    json={"ticket_number": t_num, "customer_email": "priya@example.com"},
                )
                self.assertEqual(limited_res.status_code, 429)
                self.assertIn("Retry-After", limited_res.headers)

                # 4. Advancing clock past window_seconds allows lookups again + check 422 malformed input
                fake_clock["t"] += 61.0
                recovered = client.post(
                    "/api/v1/tickets/status",
                    json={"ticket_number": t_num, "customer_email": "priya@example.com"},
                )
                self.assertEqual(recovered.status_code, 200)

                fake_clock["t"] += 61.0
                for bad_payload in [
                    {"ticket_number": "1", "customer_email": "priya@example.com"},
                    {"ticket_number": t_num, "customer_email": "invalid-email"},
                    {"ticket_number": t_num, "customer_email": "priya@example.com", "extra": "x"},
                ]:
                    with self.subTest(bad_payload=bad_payload):
                        bad_res = client.post("/api/v1/tickets/status", json=bad_payload)
                        self.assertEqual(bad_res.status_code, 422)

    def test_openapi_contract_documents_security_errors_and_tags(self):
        app, _, predictor, _ = self._setup_app()
        with patch("src.api.main.get_prediction_service", return_value=predictor), patch(
            "src.api.main.check_db_connection", return_value=True
        ):
            with TestClient(app) as client:
                docs_res = client.get("/docs")
                self.assertEqual(docs_res.status_code, 200)

                spec_res = client.get("/openapi.json")
                self.assertEqual(spec_res.status_code, 200)
                spec = spec_res.json()

                self.assertIn("FastAPI REST backend", spec["info"]["description"])
                tag_names = {t["name"] for t in spec.get("tags", [])}
                self.assertEqual(
                    tag_names,
                    {"Health", "Tickets", "Machine Learning", "LLM Assistant", "Analytics"},
                )

                sec_schemes = spec["components"]["securitySchemes"]
                self.assertIn("APIKeyHeader", sec_schemes)
                self.assertIn("AGENT_API_KEY", sec_schemes["APIKeyHeader"]["description"])
                self.assertIn("APIErrorResponse", spec["components"]["schemas"])

                paths = spec["paths"]
                self.assertEqual(
                    set(paths["/api/v1/tickets/status"]["post"]["responses"].keys()),
                    {"200", "404", "422", "429"},
                )
                self.assertEqual(
                    set(paths["/api/v1/tickets/{ticket_identifier}/assign"]["post"]["responses"].keys()),
                    {"200", "401", "403", "404", "409", "422"},
                )
                self.assertEqual(
                    set(paths["/api/v1/analytics/summary"]["get"]["responses"].keys()),
                    {"200", "401", "403"},
                )
                self.assertEqual(
                    set(paths["/api/v1/tickets/{ticket_identifier}/summarize"]["post"]["responses"].keys()),
                    {"200", "401", "403", "404", "422"},
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
