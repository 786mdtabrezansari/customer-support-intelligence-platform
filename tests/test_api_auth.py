"""Auth & RBAC matrix tests for Phase 6 Step 6.4 FastAPI endpoints."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.dependencies import get_prediction_service_dep
from src.api.main import create_app
from src.core.config import Settings
from src.database.session import Base, create_db_engine, get_db


class _StubPredictionService:
    """Fast deterministic predictor stub keeping auth tests independent of joblib I/O."""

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
        from src.services.routing_service import route_ticket

        routed = route_ticket(
            category="PAYMENT",
            predicted_priority="HIGH",
            category_confidence=0.92,
            priority_confidence=0.89,
            priority_override=priority_override,
            created_at=created_at,
        )
        return {
            "predicted_category": "PAYMENT",
            "predicted_priority": "HIGH",
            "category_confidence": 0.92,
            "priority_confidence": 0.89,
            "confidence_threshold": 0.65,
            "latency_ms": 1.1,
            **routed,
        }


class APIAuthRBACTestCase(unittest.TestCase):
    """Verify server-enforced API-key auth, RBAC rules, and spoof-rejection."""

    AGENT_KEY = "test-agent-secret-key-1111"
    SUPERVISOR_KEY = "test-supervisor-secret-key-2222"

    def _build_client(self, *, agent_key=AGENT_KEY, supervisor_key=SUPERVISOR_KEY):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        db_path = Path(tmp_dir.name) / "api_auth.db"
        eng = create_db_engine(f"sqlite:///{db_path.as_posix()}")
        self.addCleanup(eng.dispose)
        Base.metadata.create_all(bind=eng)
        TestSession = sessionmaker(
            bind=eng,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )

        test_settings = Settings(
            _env_file=None,
            DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
            AGENT_API_KEY=agent_key,
            SUPERVISOR_API_KEY=supervisor_key,
            OPENAI_API_KEY=None,
        )
        stub_pred = _StubPredictionService()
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
        app.dependency_overrides[get_prediction_service_dep] = lambda: stub_pred
        with patch("src.api.main.get_prediction_service", return_value=stub_pred), patch(
            "src.api.main.check_db_connection", return_value=True
        ):
            client = TestClient(app)
            self.addCleanup(client.close)
            return client

    def _sample_ticket_payload(self, **extra):
        payload = {
            "customer_name": "Rahul Kumar",
            "customer_email": "rahul@example.com",
            "subject": "Double charge ORD-88123",
            "description": "Charged twice on my Visa card for ORD-88123.",
            "channel": "WEB",
        }
        payload.update(extra)
        return payload

    def test_missing_invalid_and_unconfigured_keys_fail_closed_401(self):
        client = self._build_client()
        agent_h = {"X-API-Key": self.AGENT_KEY}
        bad_h = {"X-API-Key": "wrong-key-value"}

        # Create one ticket publicly so target endpoints have a valid ticket number
        created = client.post("/api/v1/tickets", json=self._sample_ticket_payload())
        self.assertEqual(created.status_code, 201)
        ticket_no = created.json()["ticket_number"]
        self.assertEqual(created.json()["events"][0]["triggered_by"], "CUSTOMER")

        # Invalid explicit key rejected even on public POST /tickets
        bad_create = client.post(
            "/api/v1/tickets",
            json=self._sample_ticket_payload(),
            headers=bad_h,
        )
        self.assertEqual(bad_create.status_code, 401)
        self.assertNotIn(self.AGENT_KEY, bad_create.text)
        self.assertNotIn(self.SUPERVISOR_KEY, bad_create.text)

        protected_calls = [
            ("GET", "/api/v1/tickets", None),
            ("GET", f"/api/v1/tickets/{ticket_no}", None),
            ("POST", f"/api/v1/tickets/{ticket_no}/assign", {"agent_name": "Priya"}),
            ("POST", f"/api/v1/tickets/{ticket_no}/reply", {"message_body": "Working on it."}),
            ("PATCH", f"/api/v1/tickets/{ticket_no}/priority", {"new_priority": "CRITICAL"}),
            ("POST", f"/api/v1/tickets/{ticket_no}/escalate", {"reason": "Urgent"}),
            ("POST", f"/api/v1/tickets/{ticket_no}/resolve", {"resolution_note": "Done"}),
            ("POST", f"/api/v1/tickets/{ticket_no}/close", {"notes": "Closed"}),
            ("POST", f"/api/v1/tickets/{ticket_no}/summarize", {"force_regenerate": False}),
            ("POST", "/api/v1/ml/predict", {"text": "Charged twice"}),
            ("GET", "/api/v1/ml/benchmarks", None),
            ("GET", "/api/v1/analytics/summary", None),
        ]
        for method, path, body in protected_calls:
            with self.subTest(method=method, path=path):
                res_missing = client.request(method, path, json=body)
                self.assertEqual(res_missing.status_code, 401)
                res_invalid = client.request(method, path, json=body, headers=bad_h)
                self.assertEqual(res_invalid.status_code, 401)

        # Verify unconfigured server keys still fail closed (401/403)
        unconfigured = self._build_client(agent_key=None, supervisor_key=None)
        self.assertEqual(unconfigured.get("/api/v1/tickets", headers=agent_h).status_code, 401)
        self.assertEqual(
            unconfigured.post(
                "/api/v1/tickets",
                json=self._sample_ticket_payload(priority_override="CRITICAL"),
            ).status_code,
            403,
        )

    def test_rbac_matrix_for_customer_agent_and_supervisor(self):
        client = self._build_client()
        agent_h = {"X-API-Key": self.AGENT_KEY}
        sup_h = {"X-API-Key": self.SUPERVISOR_KEY}

        # 1. Public & Agent priority_override on creation rejected with 403; Supervisor allowed
        res_pub_override = client.post(
            "/api/v1/tickets",
            json=self._sample_ticket_payload(priority_override="CRITICAL"),
        )
        self.assertEqual(res_pub_override.status_code, 403)

        res_agent_override = client.post(
            "/api/v1/tickets",
            json=self._sample_ticket_payload(priority_override="CRITICAL"),
            headers=agent_h,
        )
        self.assertEqual(res_agent_override.status_code, 403)

        res_sup_create = client.post(
            "/api/v1/tickets",
            json=self._sample_ticket_payload(priority_override="CRITICAL"),
            headers=sup_h,
        )
        self.assertEqual(res_sup_create.status_code, 201)
        sup_body = res_sup_create.json()
        self.assertEqual(sup_body["priority"], "CRITICAL")
        self.assertEqual(sup_body["priority_override"], "CRITICAL")
        self.assertEqual(sup_body["events"][0]["triggered_by"], "SUPERVISOR")
        ticket_no = sup_body["ticket_number"]

        # 2. Agent forbidden (403) on Supervisor-only lifecycle operations
        self.assertEqual(
            client.post(
                f"/api/v1/tickets/{ticket_no}/assign",
                json={"agent_name": "Agent_Priya"},
                headers=agent_h,
            ).status_code,
            403,
        )
        self.assertEqual(
            client.patch(
                f"/api/v1/tickets/{ticket_no}/priority",
                json={"new_priority": "LOW"},
                headers=agent_h,
            ).status_code,
            403,
        )
        self.assertEqual(
            client.post(
                f"/api/v1/tickets/{ticket_no}/escalate",
                json={"reason": "Escalate + raise", "new_priority": "CRITICAL"},
                headers=agent_h,
            ).status_code,
            403,
        )

        # 3. Supervisor succeeds on assign, priority override, and escalate with new_priority
        self.assertEqual(
            client.post(
                f"/api/v1/tickets/{ticket_no}/assign",
                json={"agent_name": "Agent_Priya", "notes": "Routing to Priya"},
                headers=sup_h,
            ).status_code,
            200,
        )
        self.assertEqual(
            client.patch(
                f"/api/v1/tickets/{ticket_no}/priority",
                json={"new_priority": "HIGH", "reason": "Verified impact"},
                headers=sup_h,
            ).status_code,
            200,
        )
        self.assertEqual(
            client.post(
                f"/api/v1/tickets/{ticket_no}/escalate",
                json={"reason": "Needs tier 2", "new_priority": "CRITICAL"},
                headers=sup_h,
            ).status_code,
            200,
        )

        # 4. Agent succeeds on read, reply, escalate (without new_priority), resolve, close, summarize, ml, analytics
        self.assertEqual(client.get("/api/v1/tickets", headers=agent_h).status_code, 200)
        self.assertEqual(client.get(f"/api/v1/tickets/{ticket_no}", headers=agent_h).status_code, 200)
        reply_res = client.post(
            f"/api/v1/tickets/{ticket_no}/reply",
            json={"message_body": "Investigating with payments team."},
            headers=agent_h,
        )
        self.assertEqual(reply_res.status_code, 200)
        self.assertEqual(reply_res.json()["events"][-1]["triggered_by"], "AGENT")

        self.assertEqual(
            client.post(
                f"/api/v1/tickets/{ticket_no}/escalate",
                json={"reason": "Need specialist confirmation"},
                headers=agent_h,
            ).status_code,
            200,
        )
        self.assertEqual(
            client.post(
                f"/api/v1/tickets/{ticket_no}/summarize",
                json={"force_regenerate": False},
                headers=agent_h,
            ).status_code,
            200,
        )
        self.assertEqual(
            client.post(
                "/api/v1/ml/predict",
                json={"text": "Charged twice ORD-88123"},
                headers=agent_h,
            ).status_code,
            200,
        )
        self.assertEqual(client.get("/api/v1/ml/benchmarks", headers=agent_h).status_code, 200)
        self.assertEqual(client.get("/api/v1/analytics/summary", headers=agent_h).status_code, 200)
        self.assertEqual(
            client.post(
                f"/api/v1/tickets/{ticket_no}/resolve",
                json={"resolution_note": "Refund settled."},
                headers=agent_h,
            ).status_code,
            200,
        )
        self.assertEqual(
            client.post(
                f"/api/v1/tickets/{ticket_no}/close",
                json={"notes": "Confirmed closed."},
                headers=agent_h,
            ).status_code,
            200,
        )

    def test_spoofed_actor_and_override_fields_rejected_422(self):
        client = self._build_client()
        sup_h = {"X-API-Key": self.SUPERVISOR_KEY}
        created = client.post("/api/v1/tickets", json=self._sample_ticket_payload()).json()
        ticket_no = created["ticket_number"]

        self.assertEqual(
            client.post(
                f"/api/v1/tickets/{ticket_no}/reply",
                json={"message_body": "Hi", "agent_name": "Spoofed"},
                headers=sup_h,
            ).status_code,
            422,
        )
        self.assertEqual(
            client.patch(
                f"/api/v1/tickets/{ticket_no}/priority",
                json={"new_priority": "CRITICAL", "triggered_by": "Spoofed"},
                headers=sup_h,
            ).status_code,
            422,
        )
        self.assertEqual(
            client.post(
                "/api/v1/ml/predict",
                json={"text": "Double charge", "priority_override": "CRITICAL"},
                headers=sup_h,
            ).status_code,
            422,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
