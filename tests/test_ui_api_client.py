"""Unit tests for src/ui/api_client.py and ADR 0006 import isolation (Phase 7 Step 7.1)."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.api_client import (
    APIClientError,
    APIConflictError,
    APIConnectionError,
    APIForbiddenError,
    APINotFoundError,
    APIRateLimitError,
    APIServerError,
    APIUnauthorizedError,
    APIValidationError,
    SupportAPIClient,
    normalize_api_base_url,
)


class TestSupportAPIClient(unittest.TestCase):
    def test_base_url_normalization_and_validation(self):
        self.assertEqual(
            normalize_api_base_url("HTTP://127.0.0.1:8000///"),
            "http://127.0.0.1:8000",
        )
        self.assertEqual(
            normalize_api_base_url("https://support.example.com/api-host/"),
            "https://support.example.com/api-host",
        )
        for bad in (
            "",
            "   ",
            "ftp://127.0.0.1:8000",
            "http://",
            "http://127.0.0.1:8000?a=1",
            "http://127.0.0.1:8000#frag",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    normalize_api_base_url(bad)

    def test_all_15_rest_operations_via_mock_transport(self):
        recorded: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body_text = request.content.decode("utf-8") if request.content else ""
            recorded.append(
                {
                    "method": request.method,
                    "path": request.url.path,
                    "params": dict(request.url.params),
                    "headers": dict(request.headers),
                    "json": json.loads(body_text) if body_text else None,
                }
            )
            return httpx.Response(200, json={"ok": True, "path": request.url.path})

        transport = httpx.MockTransport(handler)
        with SupportAPIClient(base_url="http://127.0.0.1:8000/", transport=transport) as client:
            self.assertEqual(client.health()["path"], "/health")

            client.create_ticket(
                customer_name="Alice",
                customer_email="alice@example.com",
                subject="Login outage",
                description="Cannot sign in to dashboard.",
                channel="EMAIL",
                customer_phone="+1-555-0100",
                priority_override="HIGH",
            )
            client.lookup_customer_ticket_status(
                ticket_number="TKT-2026-0001",
                customer_email="alice@example.com",
            )
            client.list_tickets(
                status="OPEN",
                priority="HIGH",
                sla_status="APPROACHING",
                requires_human_review=True,
                customer_id=42,
                assigned_to="Agent One",
                limit=25,
                offset=5,
                api_key="agent-key-1",
            )
            client.get_ticket("TKT-2026-0001", api_key="agent-key-1")
            client.assign_ticket(
                "TKT-2026-0001",
                agent_name="Agent One",
                notes="Taking ownership",
                api_key="agent-key-1",
            )
            client.post_agent_reply(
                "TKT-2026-0001",
                message_body="We are investigating.",
                api_key="agent-key-1",
            )
            client.override_priority(
                "TKT-2026-0001",
                new_priority="CRITICAL",
                reason="Enterprise outage",
                api_key="sup-key-1",
            )
            client.escalate_ticket(
                "TKT-2026-0001",
                reason="Repeated SLA breach risk",
                new_priority="CRITICAL",
                api_key="agent-key-1",
            )
            client.resolve_ticket(
                "TKT-2026-0001",
                resolution_note="Reset SSO certificate.",
                api_key="agent-key-1",
            )
            client.close_ticket(
                "TKT-2026-0001",
                notes="Confirmed with customer.",
                api_key="sup-key-1",
            )
            client.summarize_ticket(
                "TKT-2026-0001",
                force_regenerate=True,
                api_key="agent-key-1",
            )
            client.predict_triage(
                subject="Billing duplicate charge",
                description="Charged twice on invoice.",
                api_key="agent-key-1",
            )
            client.get_ml_benchmarks(api_key="sup-key-1")
            client.get_analytics_summary(api_key="agent-key-1")

        self.assertEqual(len(recorded), 15)
        expected = [
            ("GET", "/health"),
            ("POST", "/api/v1/tickets"),
            ("POST", "/api/v1/tickets/status"),
            ("GET", "/api/v1/tickets"),
            ("GET", "/api/v1/tickets/TKT-2026-0001"),
            ("POST", "/api/v1/tickets/TKT-2026-0001/assign"),
            ("POST", "/api/v1/tickets/TKT-2026-0001/reply"),
            ("PATCH", "/api/v1/tickets/TKT-2026-0001/priority"),
            ("POST", "/api/v1/tickets/TKT-2026-0001/escalate"),
            ("POST", "/api/v1/tickets/TKT-2026-0001/resolve"),
            ("POST", "/api/v1/tickets/TKT-2026-0001/close"),
            ("POST", "/api/v1/tickets/TKT-2026-0001/summarize"),
            ("POST", "/api/v1/ml/predict"),
            ("GET", "/api/v1/ml/benchmarks"),
            ("GET", "/api/v1/analytics/summary"),
        ]
        self.assertEqual([(r["method"], r["path"]) for r in recorded], expected)

        list_call = recorded[3]
        self.assertEqual(
            list_call["params"],
            {
                "limit": "25",
                "offset": "5",
                "status": "OPEN",
                "priority": "HIGH",
                "sla_status": "APPROACHING",
                "requires_human_review": "true",
                "customer_id": "42",
                "assigned_to": "Agent One",
            },
        )
        self.assertNotIn("department", list_call["params"])

        # Reject invalid customer_id before issuing any HTTP call
        with SupportAPIClient(transport=transport) as client:
            for bad_cid in (0, -1, True, "42"):
                with self.subTest(bad_cid=bad_cid):
                    with self.assertRaises(ValueError):
                        client.list_tickets(customer_id=bad_cid, api_key="agent-key-1")  # type: ignore[arg-type]
        self.assertEqual(recorded[7]["json"], {"new_priority": "CRITICAL", "reason": "Enterprise outage"})
        self.assertEqual(
            recorded[12]["json"],
            {"subject": "Billing duplicate charge", "description": "Charged twice on invoice."},
        )

    def test_per_request_api_key_not_persisted_across_calls(self):
        seen_auth_headers: list[bool] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_auth_headers.append("x-api-key" in {k.lower() for k in request.headers.keys()})
            return httpx.Response(200, json={"status": "ok"})

        client = SupportAPIClient(transport=httpx.MockTransport(handler))
        try:
            self.assertNotIn("x-api-key", {k.lower() for k in client._client.headers.keys()})
            client.get_analytics_summary(api_key="super-secret-agent-key")
            client.health()
            self.assertEqual(seen_auth_headers, [True, False])
            self.assertNotIn("x-api-key", {k.lower() for k in client._client.headers.keys()})
        finally:
            client.close()

    def test_http_error_mapping_retry_after_and_secret_safety(self):
        cases: list[tuple[int, dict, dict, type[APIClientError], str]] = [
            (401, {"detail": "Invalid API key."}, {}, APIUnauthorizedError, "Invalid API key."),
            (403, {"detail": "Supervisor privileges required."}, {}, APIForbiddenError, "Supervisor privileges required."),
            (404, {"detail": "Ticket not found."}, {}, APINotFoundError, "Ticket not found."),
            (409, {"detail": "Invalid transition CLOSED -> OPEN."}, {}, APIConflictError, "Invalid transition"),
            (
                422,
                {"detail": [{"loc": ["body", "customer_email"], "msg": "value is not a valid email"}]},
                {},
                APIValidationError,
                "customer_email: value is not a valid email",
            ),
            (429, {"detail": "Rate limit exceeded."}, {"Retry-After": "45"}, APIRateLimitError, "Rate limit exceeded."),
            (500, {"detail": "Database failure."}, {}, APIServerError, "Database failure."),
        ]

        for status_code, body, headers, exc_cls, expected_substr in cases:
            with self.subTest(status_code=status_code):
                transport = httpx.MockTransport(
                    lambda req, sc=status_code, b=body, h=headers: httpx.Response(sc, json=b, headers=h)
                )
                with SupportAPIClient(transport=transport) as client:
                    with self.assertRaises(exc_cls) as ctx:
                        client.get_analytics_summary(api_key="my-private-key-9999")
                    self.assertEqual(ctx.exception.status_code, status_code)
                    self.assertIn(expected_substr, ctx.exception.message)
                    self.assertNotIn("my-private-key-9999", str(ctx.exception))
                    if status_code == 429:
                        self.assertEqual(ctx.exception.retry_after, 45.0)

    def test_timeout_and_connection_errors_raise_api_connection_error(self):
        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        with SupportAPIClient(timeout=1.5, transport=httpx.MockTransport(timeout_handler)) as client:
            with self.assertRaises(APIConnectionError) as ctx:
                client.health()
            self.assertIn("timed out", str(ctx.exception))

        def connect_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        with SupportAPIClient(transport=httpx.MockTransport(connect_handler)) as client:
            with self.assertRaises(APIConnectionError) as ctx:
                client.health()
            self.assertIn("Unable to reach backend API", str(ctx.exception))

    def test_adr0006_ui_import_isolation_in_clean_subprocess(self):
        script = "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {str(ROOT)!r})",
                "import src.ui",
                "import src.ui.api_client",
                "import src.ui.state",
                "import src.ui.components.sla_badges",
                "import src.ui.components.sidebar",
                "import src.ui.components.kpi_header",
                "import src.ui.components.customer_portal",
                "import src.ui.components.workbench_logic",
                "import src.ui.components.agent_workbench",
                "import src.ui.components.analytics_logic",
                "import src.ui.components.model_benchmarks",
                "import src.ui.components.operational_analytics",
                "import src.ui.app",
                "forbidden_prefixes = (",
                "    'src.database',",
                "    'src.services',",
                "    'src.ml',",
                "    'src.core.config',",
                "    'src.schemas',",
                "    'sqlalchemy',",
                "    'psycopg2',",
                ")",
                "leaks = [",
                "    mod for mod in sys.modules",
                "    if mod == 'sqlalchemy' or mod == 'psycopg2' or any(",
                "        mod == prefix or mod.startswith(prefix + '.')",
                "        for prefix in forbidden_prefixes",
                "    )",
                "]",
                "assert not leaks, f'ADR 0006 import isolation violated: {leaks}'",
                "print('ISOLATION_OK')",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("ISOLATION_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
