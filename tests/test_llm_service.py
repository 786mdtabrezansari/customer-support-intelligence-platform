"""Unit tests for src/services/llm_service.py (Phase 6 Step 6.3, mocked HTTP only)."""

from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sys
import tempfile
import unittest

import httpx
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database.models import Ticket
from src.database.session import Base, create_db_engine
from src.schemas.llm import LLMSummarizeResponse
from src.services.llm_service import (
    CACHED_DRAFT_MODEL,
    LLMService,
    TEMPLATE_FALLBACK_MODEL,
    generate_summary_and_reply,
)
from src.services.routing_service import TicketPriority, get_sla_durations
from src.services.ticket_service import TicketNotFoundError, TicketService


class _StubPredictionService:
    """Fast deterministic predictor stub keeping LLMService tests isolated from joblib artifacts."""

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
            "predicted_priority": self.priority,
            "category_confidence": self.cat_conf,
            "priority_confidence": self.prio_conf,
            "latency_ms": 1.2,
            **routed,
        }


class LLMServiceTestCase(unittest.TestCase):
    """Comprehensive tests for SLA-aware LLM summarization, guards, fallback, and caching."""

    def _make_sqlite_session_factory(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        db_path = Path(tmp_dir.name) / "test_llm_service.db"
        eng = create_db_engine(f"sqlite:///{db_path.as_posix()}")
        self.addCleanup(eng.dispose)
        Base.metadata.create_all(bind=eng)
        return sessionmaker(bind=eng, autocommit=False, autoflush=False, expire_on_commit=False)

    def _create_ticket(
        self,
        db,
        *,
        created_at: datetime,
        priority: str = "HIGH",
        category: str = "PAYMENT",
        cat_conf: float = 0.92,
        prio_conf: float = 0.88,
        subject: str = "Duplicate charge on order ORD-88123",
        description: str = "I was charged twice on my Visa card for order ORD-88123.",
    ) -> dict:
        svc = TicketService(
            prediction_service=_StubPredictionService(
                category=category,
                priority=priority,
                cat_conf=cat_conf,
                prio_conf=prio_conf,
            )
        )
        return svc.create_ticket(
            db,
            customer_name="Priya Sharma",
            customer_email="priya@example.com",
            subject=subject,
            description=description,
            created_at=created_at,
        )

    def test_all_four_priorities_use_resolution_sla_primary_and_include_response_sla(self):
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        expected = {
            TicketPriority.CRITICAL: (1, 4),
            TicketPriority.HIGH: (4, 12),
            TicketPriority.MEDIUM: (12, 24),
            TicketPriority.LOW: (24, 48),
        }

        for prio, (resp_h, res_h) in expected.items():
            with self.subTest(priority=prio.value):
                durations = get_sla_durations(prio)
                self.assertEqual(durations["response_hours"], resp_h)
                self.assertEqual(durations["resolution_hours"], res_h)
                deadline = t0 + timedelta(hours=res_h)

                draft = generate_summary_and_reply(
                    customer_name="Priya Sharma",
                    subject="Order issue",
                    description="Please assist with my order right away.",
                    category="PAYMENT",
                    priority=prio.value,
                    sla_target_hours=res_h,
                    sla_deadline=deadline,
                    response_hours=resp_h,
                    response_sla_status="ON_TRACK",
                    resolution_sla_status="ON_TRACK",
                    response_remaining_minutes=float(resp_h * 60),
                    resolution_remaining_minutes=float(res_h * 60),
                    api_key=None,
                )
                self.assertEqual(draft["source"], "fallback")
                self.assertEqual(draft["model_used"], TEMPLATE_FALLBACK_MODEL)
                self.assertEqual(draft["sla_target_hours"], res_h)
                self.assertEqual(draft["sla_deadline"], deadline)
                self.assertIn(f"Response SLA: {resp_h}h", draft["urgency_banner"])
                self.assertIn(f"Resolution SLA: {res_h}h", draft["urgency_banner"])
                self.assertIn("awaiting first response", draft["urgency_banner"])

                validated = LLMSummarizeResponse(ticket_number="CS-10001", **draft)
                self.assertEqual(validated.sla_target_hours, res_h)

    def test_mocked_openai_success_persists_draft_and_uses_no_sentiment(self):
        SessionFactory = self._make_sqlite_session_factory()
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        captured_requests: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured_requests.append(
                {
                    "url": str(request.url),
                    "auth": request.headers.get("Authorization"),
                    "body": json.loads(request.content.decode("utf-8")),
                }
            )
            content = json.dumps(
                {
                    "summary": (
                        "Priya Sharma reported a duplicate Visa charge for order ORD-88123. "
                        "She is requesting verification and prompt reversal."
                    ),
                    "suggested_action": "Verify gateway settlement logs and issue a duplicate-charge refund.",
                    "suggested_reply": (
                        "Dear Priya Sharma, thank you for contacting us about order ORD-88123. "
                        "Our Payments team is reviewing the duplicate charge under our 12-hour resolution SLA."
                    ),
                }
            )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": f"```json\n{content}\n```"}}]},
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(client.close)

        with SessionFactory() as db:
            created = self._create_ticket(db, created_at=t0, priority="HIGH")
            llm = LLMService(api_key="sk-test-secret-9999", model="gpt-4o-mini", http_client=client)

            result = llm.summarize_ticket(
                db,
                created["ticket_number"],
                now=t0 + timedelta(minutes=30),
            )
            validated = LLMSummarizeResponse.model_validate(result)

            self.assertEqual(validated.ticket_number, created["ticket_number"])
            self.assertEqual(validated.source, "llm")
            self.assertEqual(validated.model_used, "gpt-4o-mini")
            self.assertEqual(validated.sla_target_hours, 12)
            self.assertEqual(validated.sla_deadline, t0 + timedelta(hours=12))
            self.assertIn("Response SLA: 4h", validated.urgency_banner)
            self.assertIn("Resolution SLA: 12h", validated.urgency_banner)

            # Verify mocked request structure and absence of sentiment
            self.assertEqual(len(captured_requests), 1)
            self.assertEqual(captured_requests[0]["auth"], "Bearer sk-test-secret-9999")
            prompt_blob = json.dumps(captured_requests[0]["body"]["messages"]).lower()
            self.assertIn("resolution sla target", prompt_blob)
            self.assertIn("response sla target", prompt_blob)
            self.assertNotIn("customer sentiment", prompt_blob)

            # Verify DB persistence
            row = db.get(Ticket, created["id"])
            assert row is not None
            self.assertEqual(row.llm_summary, validated.summary)
            self.assertEqual(row.suggested_response, validated.suggested_reply)

    def test_openai_failures_fall_back_safely_without_raising_or_leaking_key(self):
        SessionFactory = self._make_sqlite_session_factory()
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        secret_key = "sk-super-secret-leak-check-1234"

        def failing_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": "upstream unavailable"})

        def malformed_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": {"content": "not-json"}}]})

        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        for idx, handler in enumerate([failing_handler, malformed_handler, timeout_handler]):
            with self.subTest(case=idx):
                client = httpx.Client(transport=httpx.MockTransport(handler))
                self.addCleanup(client.close)
                with SessionFactory() as db:
                    created = self._create_ticket(db, created_at=t0, priority="MEDIUM")
                    llm = LLMService(api_key=secret_key, model="gpt-4o-mini", http_client=client)

                    # Alembic's fileConfig during earlier suite tests can disable existing loggers.
                    logging.getLogger("src.services.llm_service").disabled = False
                    with self.assertLogs("src.services.llm_service", level="WARNING") as cm:
                        res = llm.summarize_ticket(db, created["id"], now=t0 + timedelta(hours=1))

                    self.assertEqual(res["source"], "fallback")
                    self.assertEqual(res["model_used"], TEMPLATE_FALLBACK_MODEL)
                    self.assertEqual(res["sla_target_hours"], 24)
                    LLMSummarizeResponse.model_validate(res)
                    self.assertNotIn(secret_key, "\n".join(cm.output))

    def test_cached_response_returns_cached_source_and_recomputes_live_sla_fields(self):
        SessionFactory = self._make_sqlite_session_factory()
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        call_count = 0

        def counting_handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "summary": f"Generated summary v{call_count}. Second concise sentence.",
                                        "suggested_action": "Initial LLM action.",
                                        "suggested_reply": f"Dear Priya Sharma, drafted reply v{call_count}.",
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        client = httpx.Client(transport=httpx.MockTransport(counting_handler))
        self.addCleanup(client.close)

        with SessionFactory() as db:
            created = self._create_ticket(db, created_at=t0, priority="CRITICAL")
            llm = LLMService(api_key="sk-test-cache", model="gpt-4o-mini", http_client=client)

            # First call populates DB cache via LLM
            first = llm.summarize_ticket(
                db, created["ticket_number"].lower(), now=t0 + timedelta(minutes=15)
            )
            self.assertEqual(first["source"], "llm")
            self.assertEqual(call_count, 1)
            self.assertIn("ON_TRACK", first["urgency_banner"])

            # Second call later (CRITICAL Resolution SLA=4h, 3h20m elapsed => APPROACHING_DEADLINE)
            # Must hit DB cache (0 HTTP calls), return source="cached", model_used="cached-draft",
            # and recompute urgency_banner & suggested_action live!
            second = llm.summarize_ticket(
                db,
                created["ticket_number"],
                force_regenerate=False,
                now=t0 + timedelta(hours=3, minutes=20),
            )
            validated_cached = LLMSummarizeResponse.model_validate(second)
            self.assertEqual(call_count, 1)
            self.assertEqual(validated_cached.source, "cached")
            self.assertEqual(validated_cached.model_used, CACHED_DRAFT_MODEL)
            self.assertEqual(validated_cached.summary, first["summary"])
            self.assertEqual(validated_cached.suggested_reply, first["suggested_reply"])
            self.assertIn("Response SLA: 1h [BREACHED", validated_cached.urgency_banner)
            self.assertIn("Resolution SLA: 4h [APPROACHING", validated_cached.urgency_banner)
            self.assertIn("Resolution deadline approaching", validated_cached.suggested_action)

            # Force regenerate calls OpenAI again and overwrites cached summary/reply
            third = llm.summarize_ticket(
                db,
                created["ticket_number"],
                force_regenerate=True,
                now=t0 + timedelta(hours=3, minutes=20),
            )
            self.assertEqual(call_count, 2)
            self.assertEqual(third["source"], "llm")
            self.assertIn("v2", third["summary"])
            self.assertIn("v2", third["suggested_reply"])

    def test_breached_approaching_resolved_and_human_review_guards(self):
        SessionFactory = self._make_sqlite_session_factory()
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

        # Mock an unruly LLM that tries to promise "within 4 hours" on a BREACHED ticket
        # and forgets "Human review required" in suggested_action.
        def unruly_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "summary": "Critical issue reported. Needs verification.",
                                        "suggested_action": "Check payment gateway.",
                                        "suggested_reply": (
                                            "Dear Priya Sharma, we will resolve this within 4 hours."
                                        ),
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        client = httpx.Client(transport=httpx.MockTransport(unruly_handler))
        self.addCleanup(client.close)

        with SessionFactory() as db:
            # Low confidence triggers requires_human_review=True & MEDIUM fallback priority (24h res / 12h resp)
            created = self._create_ticket(
                db,
                created_at=t0,
                priority="CRITICAL",
                cat_conf=0.40,
                prio_conf=0.45,
            )
            self.assertTrue(created["requires_human_review"])

            llm = LLMService(api_key="sk-test-guard", model="gpt-4o-mini", http_client=client)

            # 1) Approaching deadline at +20h (MEDIUM=24h, 4h remaining) -> guard rejects 24h promise
            # Build an approaching-case response check first using generate_summary_and_reply
            approaching = generate_summary_and_reply(
                customer_name="Priya Sharma",
                subject="Urgent payment review",
                description="Charged twice for order.",
                category="PAYMENT",
                priority="MEDIUM",
                sla_target_hours=24,
                sla_deadline=t0 + timedelta(hours=24),
                response_hours=12,
                response_sla_status="BREACHED",
                resolution_sla_status="APPROACHING_DEADLINE",
                response_remaining_minutes=-480.0,
                resolution_remaining_minutes=240.0,
                requires_human_review=True,
                api_key="sk-test-guard",
                http_client=client,
            )
            # 4h * 60 == 240.0 <= 240.0; verify fallback/guard with a tighter 45m window:
            approaching_tight = generate_summary_and_reply(
                customer_name="Priya Sharma",
                subject="Urgent payment review",
                description="Charged twice for order.",
                category="PAYMENT",
                priority="MEDIUM",
                sla_target_hours=24,
                sla_deadline=t0 + timedelta(hours=24),
                response_hours=12,
                response_sla_status="BREACHED",
                resolution_sla_status="APPROACHING_DEADLINE",
                response_remaining_minutes=-675.0,
                resolution_remaining_minutes=45.0,
                requires_human_review=True,
                api_key="sk-test-guard",
                http_client=client,
            )
            self.assertIn("Resolution SLA: 24h [APPROACHING", approaching_tight["urgency_banner"])
            self.assertNotIn("within 4 hours", approaching_tight["suggested_reply"].lower())
            self.assertIn("approaching its resolution deadline", approaching_tight["suggested_reply"])
            self.assertTrue(approaching["suggested_action"].startswith("Human review required:"))

            # 2) Breached at +30h (exceeded 24h resolution SLA)
            breached = llm.summarize_ticket(
                db,
                created["ticket_number"],
                now=t0 + timedelta(hours=30),
            )
            self.assertIn("HUMAN REVIEW REQUIRED", breached["urgency_banner"])
            self.assertIn("Resolution SLA: 24h [BREACHED", breached["urgency_banner"])
            self.assertTrue(breached["suggested_action"].startswith("Human review required:"))
            # Guard must replace the conflicting "within 4 hours" promise
            self.assertNotIn("within 4 hours", breached["suggested_reply"].lower())
            self.assertIn("exceeded our target resolution deadline", breached["suggested_reply"])

            # 3) Post agent reply and resolve ticket, then force regenerate -> resolved guard & frozen banner
            ticket_svc = TicketService(
                prediction_service=_StubPredictionService(priority="CRITICAL", cat_conf=0.40, prio_conf=0.45)
            )
            ticket_svc.post_agent_reply(
                db,
                created["ticket_number"],
                "Investigating now.",
                agent_name="agent.alex",
                reply_at=t0 + timedelta(hours=31),
            )
            ticket_svc.resolve_ticket(
                db,
                created["ticket_number"],
                resolution_note="Refund issued.",
                resolved_at=t0 + timedelta(hours=32),
            )
            resolved_res = llm.summarize_ticket(
                db,
                created["ticket_number"],
                force_regenerate=True,
                now=t0 + timedelta(hours=35),
            )
            self.assertIn("frozen", resolved_res["urgency_banner"])
            self.assertIn("resolved", resolved_res["urgency_banner"])
            self.assertNotIn("within 4 hours", resolved_res["suggested_reply"].lower())
            self.assertIn("marked resolved", resolved_res["suggested_reply"].lower())

    def test_lookup_errors_and_commit_false_ownership(self):
        SessionFactory = self._make_sqlite_session_factory()
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

        with SessionFactory() as db:
            created = self._create_ticket(db, created_at=t0, priority="LOW")
            llm = LLMService(api_key=None)

            with self.assertRaises(TicketNotFoundError):
                llm.summarize_ticket(db, "CS-99999")
            with self.assertRaises(TicketNotFoundError):
                llm.summarize_ticket(db, "")

            res = llm.summarize_ticket(
                db,
                str(created["id"]),
                now=t0 + timedelta(hours=2),
                commit=False,
            )
            self.assertEqual(res["source"], "fallback")
            self.assertEqual(res["sla_target_hours"], 48)
            self.assertIn("Response SLA: 24h", res["urgency_banner"])
            self.assertIn("Resolution SLA: 48h", res["urgency_banner"])

            # Rolling back when commit=False discards the uncommitted summary write
            db.rollback()
            row = db.get(Ticket, created["id"])
            assert row is not None
            self.assertIsNone(row.llm_summary)
            self.assertIsNone(row.suggested_response)


if __name__ == "__main__":
    unittest.main(verbosity=2)
