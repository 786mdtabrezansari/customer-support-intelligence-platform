"""Unit & compatibility tests for src/schemas/ (Phase 6 Step 6.2)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database.repository import ModelEvaluationRepository
from src.database.seed import seed_model_evaluations
from src.database.session import Base, create_db_engine
from src.schemas.llm import LLMSummarizeRequest, LLMSummarizeResponse
from src.schemas.ml import (
    MLPredictRequest,
    MLPredictResponse,
    ModelBenchmarkResponse,
    ModelEvaluationItem,
)
from src.schemas.ticket import (
    CustomerTicketStatusRequest,
    CustomerTicketStatusResponse,
    HealthResponse,
    TicketAnalyticsResponse,
    TicketAssignRequest,
    TicketCloseRequest,
    TicketCreateRequest,
    TicketDetailResponse,
    TicketEscalateRequest,
    TicketFilterParams,
    TicketListResponse,
    TicketPriorityOverrideRequest,
    TicketReplyRequest,
    TicketResolveRequest,
)
from src.services.prediction_service import get_prediction_service
from src.services.routing_service import TicketPriority
from src.services.ticket_service import TicketService


class TestSchemas(unittest.TestCase):
    def test_schema_imports_do_not_initialize_ml_models_or_open_db_connections(self):
        script = "\n".join(
            [
                "import sys",
                "from unittest.mock import patch",
                "import sqlalchemy",
                "import psycopg2",
                "with patch.object(sqlalchemy.engine.Engine, 'connect', side_effect=AssertionError('DB connect called')), \\",
                "     patch.object(psycopg2, 'connect', side_effect=AssertionError('psycopg2 connect called')):",
                "    import src.schemas.ml, src.schemas.ticket, src.schemas.llm",
                "bad_mods = [",
                "    m for m in ('sklearn', 'joblib', 'scipy', 'numpy', 'pandas', 'src.services.prediction_service')",
                "    if m in sys.modules",
                "]",
                "assert not bad_mods, f'Unexpected ML modules imported: {bad_mods}'",
                "print('OK')",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "OK")

    def test_ticket_create_request_validation_and_punctuation_rejection(self):
        for ch in ["web", "EMAIL", "Chat", "whatsapp"]:
            with self.subTest(channel=ch):
                req = TicketCreateRequest.model_validate(
                    {
                        "customer_name": "  Rahul Kumar  ",
                        "customer_email": "  Rahul.Kumar@Example.COM ",
                        "customer_phone": "   ",
                        "subject": "Charged twice ORD-88123",
                        "description": "Charged ₹2,499 twice on Visa card.",
                        "channel": ch,
                        "priority_override": " high ",
                    }
                )
                self.assertEqual(req.customer_name, "Rahul Kumar")
                self.assertEqual(req.customer_email, "rahul.kumar@example.com")
                self.assertIsNone(req.customer_phone)
                self.assertEqual(req.channel, ch.strip().upper())
                self.assertEqual(req.priority_override, TicketPriority.HIGH)

        invalid_payloads = [
            {"customer_email": "not-an-email"},
            {"channel": "SMS"},
            {"priority_override": "URGENT"},
            {"subject": "   "},
            {"description": "\n\t"},
            {"subject": "???", "description": "!!! ---"},
            {"triggered_by": "SUPERVISOR"},
            {"extra_field": "unexpected"},
        ]
        base = {
            "customer_name": "Rahul",
            "customer_email": "rahul@example.com",
            "subject": "Order issue",
            "description": "Order delayed",
        }
        for override in invalid_payloads:
            with self.subTest(override=override):
                payload = {**base, **override}
                with self.assertRaises(ValidationError):
                    TicketCreateRequest.model_validate(payload)

    def test_lifecycle_schemas_forbid_spoofable_actor_fields(self):
        assign = TicketAssignRequest(agent_name=" Agent_Priya ", notes="  ")
        self.assertEqual(assign.agent_name, "Agent_Priya")
        self.assertIsNone(assign.notes)
        with self.assertRaises(ValidationError):
            TicketAssignRequest.model_validate(
                {"agent_name": "Agent_Priya", "triggered_by": "SUPERVISOR"}
            )

        reply = TicketReplyRequest(message_body=" Checking now. ")
        self.assertEqual(reply.message_body, "Checking now.")
        for bad in [{"agent_name": "Other"}, {"triggered_by": "ADMIN"}, {"message_body": "  "}]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValidationError):
                    TicketReplyRequest.model_validate({"message_body": "Hi", **bad})

        with self.assertRaises(ValidationError):
            TicketPriorityOverrideRequest.model_validate(
                {"new_priority": "CRITICAL", "triggered_by": "SUPERVISOR"}
            )
        with self.assertRaises(ValidationError):
            TicketEscalateRequest.model_validate({"reason": "Need L2", "triggered_by": "AGENT"})
        with self.assertRaises(ValidationError):
            TicketResolveRequest.model_validate(
                {"resolution_note": "Done", "triggered_by": "AGENT"}
            )
        with self.assertRaises(ValidationError):
            TicketCloseRequest.model_validate({"notes": "Closed", "triggered_by": "AGENT"})
        with self.assertRaises(ValidationError):
            LLMSummarizeRequest.model_validate({"force_regenerate": True, "unknown": 1})

    def test_ml_predict_request_exclusivity_no_override_and_preprocessing_guard(self):
        # Valid combinations
        r_text = MLPredictRequest(text="Charged ₹2,499 twice ORD-88123")
        self.assertEqual(r_text.text, "Charged ₹2,499 twice ORD-88123")

        r_subj = MLPredictRequest(subject="Login alert from Delhi")
        self.assertEqual(r_subj.subject, "Login alert from Delhi")

        r_desc = MLPredictRequest(description="Checkout throws HTTP 500")
        self.assertEqual(r_desc.description, "Checkout throws HTTP 500")

        r_both = MLPredictRequest(subject="Cancel", description="Cancel ORD-77123")
        self.assertEqual(r_both.subject, "Cancel")

        # Invalid combinations: override forbidden, mixed inputs, empty, whitespace, punctuation-only
        bad_cases = [
            {"text": "Double charge", "priority_override": "CRITICAL"},
            {"text": "Double charge", "subject": "Payment"},
            {"text": "Double charge", "description": "Charged twice"},
            {},
            {"text": "   \n\t  "},
            {"subject": "  ", "description": "   "},
            {"text": "!!! ??? ---"},
            {"subject": "###", "description": "... !!!"},
        ]
        for payload in bad_cases:
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError):
                    MLPredictRequest.model_validate(payload)

    def test_ticket_and_ml_response_compatibility_including_breached_sla(self):
        predictor = get_prediction_service()
        predictor.load_models()

        pred_out = predictor.predict_and_route(
            subject="Charged twice ORD-88123",
            description="I was charged ₹2,499 twice on my Visa card for ORD-88123.",
        )
        ml_resp = MLPredictResponse.model_validate(pred_out)
        self.assertEqual(ml_resp.predicted_category, "PAYMENT")

        with tempfile.TemporaryDirectory() as tmp:
            eng = create_db_engine(f"sqlite:///{Path(tmp) / 'schema_compat.db'}")
            Base.metadata.create_all(eng)
            TestSession = sessionmaker(bind=eng, autocommit=False, autoflush=False, expire_on_commit=False, class_=Session)
            svc = TicketService(prediction_service=predictor)
            t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)

            try:
                with TestSession() as db:
                    created = svc.create_ticket(
                        db,
                        customer_name="Priya",
                        customer_email="priya@example.com",
                        subject="Charged twice ORD-88123",
                        description="I was charged ₹2,499 twice on my Visa card for ORD-88123.",
                        created_at=t0,
                    )
                    created_model = TicketDetailResponse.model_validate(created)
                    self.assertIsNotNone(created_model.inference_latency_ms)

                    # Force a Response SLA breach (+30h) so negative remaining_minutes & ratio >= 1.0 are tested
                    replied = svc.post_agent_reply(
                        db,
                        created["ticket_number"],
                        "Late follow-up after deadline.",
                        agent_name="AGENT",
                        reply_at=t0 + timedelta(hours=30),
                    )
                    replied_model = TicketDetailResponse.model_validate(replied)
                    self.assertTrue(replied_model.response_sla_breached)
                    self.assertLess(replied_model.response_remaining_minutes, 0.0)
                    self.assertGreaterEqual(replied_model.response_elapsed_ratio, 1.0)
                    self.assertIsNone(replied_model.inference_latency_ms)

                    listing = svc.list_tickets(db, now=t0 + timedelta(hours=30))
                    list_model = TicketListResponse.model_validate(listing)
                    self.assertEqual(list_model.total, 1)

                    analytics = svc.get_analytics_summary(db, now=t0 + timedelta(hours=30))
                    analytics_model = TicketAnalyticsResponse.model_validate(analytics)
                    self.assertEqual(analytics_model.total_tickets, 1)
                    self.assertEqual(analytics_model.mttr_by_category, {})
                    self.assertEqual(analytics_model.mttr_by_department, {})
                    self.assertFalse(hasattr(analytics_model, "by_sentiment"))

                    # Backward compatibility: omitting mttr_by_category/mttr_by_department defaults to {}
                    legacy_payload = {
                        k: v
                        for k, v in analytics.items()
                        if k not in {"mttr_by_category", "mttr_by_department"}
                    }
                    legacy_model = TicketAnalyticsResponse.model_validate(legacy_payload)
                    self.assertEqual(legacy_model.mttr_by_category, {})
                    self.assertEqual(legacy_model.mttr_by_department, {})

                    enriched_model = TicketAnalyticsResponse.model_validate(
                        {
                            **legacy_payload,
                            "mttr_hours": 3.5,
                            "mttr_by_category": {"PAYMENT": 2.5, "REFUND": 4.5},
                            "mttr_by_department": {"PAYMENTS": 3.5},
                        }
                    )
                    self.assertEqual(enriched_model.mttr_by_category, {"PAYMENT": 2.5, "REFUND": 4.5})
                    self.assertEqual(enriched_model.mttr_by_department, {"PAYMENTS": 3.5})

                    # Verify ORM from_attributes=True on ModelEvaluationItem
                    seed_model_evaluations(db)
                    db.commit()
                    eval_repo = ModelEvaluationRepository()
                    cat_orms = eval_repo.list_all(db, task_name="category")
                    prio_orms = eval_repo.list_all(db, task_name="priority")
                    best_orms = eval_repo.get_best_models(db)

                    bench = ModelBenchmarkResponse(
                        category_models=[ModelEvaluationItem.model_validate(r) for r in cat_orms],
                        priority_models=[ModelEvaluationItem.model_validate(r) for r in prio_orms],
                        best_models={k: ModelEvaluationItem.model_validate(v) for k, v in best_orms.items()},
                    )
                    self.assertEqual(len(bench.category_models), 4)
                    self.assertEqual(len(bench.priority_models), 4)
                    self.assertEqual(bench.best_models["category"].model_name, "LogisticRegression")
            finally:
                eng.dispose()

    def test_filter_bounds_llm_and_health_responses(self):
        f_ok = TicketFilterParams.model_validate({"status": " open ", "limit": 25, "offset": 0})
        self.assertEqual(f_ok.limit, 25)

        for bad in [{"limit": 0}, {"limit": 201}, {"offset": -1}, {"customer_id": 0}]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValidationError):
                    TicketFilterParams.model_validate(bad)

        llm_resp = LLMSummarizeResponse(
            ticket_number="CS-10001",
            summary="Customer charged twice. Requests refund.",
            urgency_banner="SLA: 4 Hours | Deadline: 2026-12-01T14:00:00Z",
            suggested_action="Verify payment gateway settlement and initiate reversal.",
            suggested_reply="Dear Priya, we will update you within 4 hours.",
            source="fallback",
            sla_target_hours=4,
            sla_deadline=datetime(2026, 12, 1, 14, 0, tzinfo=timezone.utc),
            model_used="template-fallback",
        )
        self.assertEqual(llm_resp.source, "fallback")

        cached_resp = LLMSummarizeResponse(
            ticket_number="CS-10001",
            summary="Customer charged twice. Requests refund.",
            urgency_banner=(
                "Priority: CRITICAL | Response SLA: 1h [ON_TRACK - 45m left, awaiting first response] "
                "| Resolution SLA: 4h [ON_TRACK - 3h 45m left | Deadline: 2026-12-01T14:00:00Z]"
            ),
            suggested_action="Verify payment gateway settlement and initiate reversal.",
            suggested_reply="Dear Priya, we are prioritizing your billing review.",
            source="cached",
            sla_target_hours=4,
            sla_deadline=datetime(2026, 12, 1, 14, 0, tzinfo=timezone.utc),
            model_used="cached-draft",
        )
        self.assertEqual(cached_resp.source, "cached")
        self.assertEqual(cached_resp.model_used, "cached-draft")

        llm_live_resp = cached_resp.model_copy(
            update={"source": "llm", "model_used": "gpt-4o-mini"}
        )
        LLMSummarizeResponse.model_validate(llm_live_resp.model_dump())

        with self.assertRaises(ValidationError):
            LLMSummarizeResponse.model_validate({**cached_resp.model_dump(), "source": "unknown"})

        health = HealthResponse(
            status="ok",
            app_name="Customer Support Intelligence Platform",
            api_version="1.0.0",
            environment="development",
            database_connected=True,
            models_loaded=True,
        )
        self.assertEqual(health.status, "ok")

    def test_customer_ticket_status_schemas_validation_and_sanitization(self):
        req = CustomerTicketStatusRequest.model_validate(
            {
                "ticket_number": "  cs-10001  ",
                "customer_email": "  Priya.Sharma@Example.COM ",
            }
        )
        self.assertEqual(req.ticket_number, "CS-10001")
        self.assertEqual(req.customer_email, "priya.sharma@example.com")

        for bad in [
            {"ticket_number": "1", "customer_email": "priya@example.com"},
            {"ticket_number": "CS-ABC", "customer_email": "priya@example.com"},
            {"ticket_number": "CS-10001", "customer_email": "not-an-email"},
            {"ticket_number": "CS-10001", "customer_email": "priya@example.com", "extra": 1},
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValidationError):
                    CustomerTicketStatusRequest.model_validate(bad)

        expected_safe_fields = {
            "ticket_number",
            "subject",
            "channel",
            "status",
            "priority",
            "department",
            "sla_status",
            "sla_response_deadline",
            "sla_resolution_deadline",
            "first_responded_at",
            "resolved_at",
            "created_at",
            "updated_at",
            "messages",
        }
        self.assertEqual(set(CustomerTicketStatusResponse.model_fields.keys()), expected_safe_fields)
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
            "predicted_sentiment",
        ):
            self.assertNotIn(forbidden, CustomerTicketStatusResponse.model_fields)


if __name__ == "__main__":
    unittest.main(verbosity=2)
