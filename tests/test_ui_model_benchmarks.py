"""AppTest and ADR 0006 isolation tests for Model Benchmarks Dashboard (Phase 7 Step 7.5.2)."""

import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.api_client import SupportAPIClient
from src.ui.state import ROLE_AGENT, ROLE_SUPERVISOR, sign_out_staff

_BENCHMARKS_HARNESS = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
from src.ui.components.model_benchmarks import render_model_benchmarks_view
render_model_benchmarks_view()
"""


def _build_four_model_payload(*, best_cat: str = "LogisticRegression", best_prio: str = "CalibratedLinearSVC") -> dict:
    cat_labels = ["ACCOUNT", "CANCELLATION", "DELIVERY", "PAYMENT", "REFUND", "TECHNICAL"]
    prio_labels = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]

    cat_cm = [[10 if i == j else 0 for j in range(6)] for i in range(6)]
    prio_cm = [[20 if i == j else 1 for j in range(4)] for i in range(4)]

    models = [
        ("LogisticRegression", 0.9910, 0.9905, 0.9902, 0.9903),
        ("MultinomialNB", 0.9820, 0.9810, 0.9805, 0.9807),
        ("CalibratedLinearSVC", 0.9890, 0.9885, 0.9880, 0.9882),
        ("RandomForest", 0.9750, 0.9742, 0.9735, 0.9738),
    ]

    category_items = []
    priority_items = []
    for idx, (name, acc, prec, rec, f1) in enumerate(models, start=1):
        category_items.append(
            {
                "id": idx,
                "task_name": "category",
                "model_name": name,
                "accuracy": acc,
                "precision_macro": prec,
                "recall_macro": rec,
                "f1_macro": f1,
                "confusion_matrix": {"labels": cat_labels, "matrix": cat_cm},
                "is_best_model": name == best_cat,
                "trained_at": "2026-11-30T14:24:00+00:00",
            }
        )
        priority_items.append(
            {
                "id": idx + 10,
                "task_name": "priority",
                "model_name": name,
                "accuracy": round(acc - 0.03, 4),
                "precision_macro": round(prec - 0.025, 4),
                "recall_macro": round(rec - 0.03, 4),
                "f1_macro": round(f1 - 0.028, 4),
                "confusion_matrix": {"labels": prio_labels, "matrix": prio_cm},
                "is_best_model": name == best_prio,
                "trained_at": "2026-11-30T14:24:00+00:00",
            }
        )

    best_cat_row = next(r for r in category_items if r["is_best_model"])
    best_prio_row = next(r for r in priority_items if r["is_best_model"])
    return {
        "category_models": category_items,
        "priority_models": priority_items,
        "best_models": {
            "category": best_cat_row,
            "priority": best_prio_row,
        },
    }


class TestModelBenchmarksDashboard(unittest.TestCase):
    @staticmethod
    def _all_rendered_text(at: AppTest) -> str:
        chunks: list[str] = []
        for group in (
            at.header,
            at.subheader,
            at.markdown,
            at.caption,
            at.text,
            at.info,
            at.success,
            at.warning,
            at.error,
        ):
            chunks.extend(str(elem.value) for elem in group)
        return "\n".join(chunks)

    def _build_factory(self, state_box: dict):
        def handler(request: httpx.Request) -> httpx.Response:
            state_box["calls"].append(
                (request.method, request.url.path, request.headers.get("X-API-Key"))
            )
            if request.url.path != "/api/v1/ml/benchmarks":
                return httpx.Response(404, json={"detail": f"Unexpected path {request.url.path}"})

            if state_box.get("connect_error"):
                raise httpx.ConnectError("Connection refused", request=request)

            status_code = state_box.get("status_code")
            if status_code == 401:
                return httpx.Response(401, json={"detail": "Invalid API key."})
            if status_code == 403:
                return httpx.Response(403, json={"detail": "Insufficient role permissions."})
            if status_code == 500:
                return httpx.Response(500, json={"detail": "Database failure while reading benchmarks."})

            payload = state_box.get("payload")
            if payload is None:
                payload = _build_four_model_payload()
            return httpx.Response(200, json=payload)

        transport = httpx.MockTransport(handler)

        def _factory(base_url=None):
            return SupportAPIClient(
                base_url=base_url or "http://127.0.0.1:8000",
                transport=transport,
            )

        return _factory

    def test_unauthenticated_visitor_makes_zero_benchmark_api_calls(self):
        state_box = {"calls": []}
        factory = self._build_factory(state_box)

        with patch("src.ui.components.model_benchmarks.get_api_client", side_effect=factory):
            at = AppTest.from_string(_BENCHMARKS_HARNESS)
            at.run()

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(state_box["calls"], [])
        self.assertEqual(len(at.get("plotly_chart")), 0)
        self.assertEqual(len(at.dataframe), 0)
        rendered = self._all_rendered_text(at)
        self.assertIn("Staff authentication is required", rendered)
        self.assertNotIn("predict", rendered.lower())
        self.assertNotIn("sentiment", rendered.lower())

    def test_agent_view_renders_tables_charts_cm_caching_refresh_and_cli_notice(self):
        state_box = {"calls": [], "payload": _build_four_model_payload()}
        factory = self._build_factory(state_box)

        with patch("src.ui.components.model_benchmarks.get_api_client", side_effect=factory):
            at = AppTest.from_string(_BENCHMARKS_HARNESS)
            at.session_state["ui_is_authenticated"] = True
            at.session_state["ui_role"] = ROLE_AGENT
            at.session_state["ui_api_key"] = "agent-secret-token-123"
            at.run()

            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(state_box["calls"]), 1)
            self.assertEqual(
                state_box["calls"][0],
                ("GET", "/api/v1/ml/benchmarks", "agent-secret-token-123"),
            )

            # Both Category & Priority dataframes and 4 Plotly charts (2 bar + 2 heatmap)
            self.assertEqual(len(at.dataframe), 2)
            cat_df = at.dataframe[0].value
            self.assertEqual(
                list(cat_df.columns),
                [
                    "Model",
                    "Best Model",
                    "Accuracy",
                    "Precision (Macro)",
                    "Recall (Macro)",
                    "F1-Score (Macro)",
                    "Trained At",
                ],
            )
            self.assertEqual(
                set(cat_df["Model"].tolist()),
                {"LogisticRegression", "MultinomialNB", "CalibratedLinearSVC", "RandomForest"},
            )
            # Ensure no weighted/log_loss/sentiment columns or text exist
            rendered = self._all_rendered_text(at)
            self.assertIn("Category Classification", rendered)
            self.assertIn("Priority Classification", rendered)
            self.assertIn("Selected Best Category Model: **LogisticRegression**", rendered)
            self.assertIn("Selected Best Priority Model: **CalibratedLinearSVC**", rendered)
            self.assertIn("python -m src.ml.train", rendered)
            self.assertIn("python -m src.database.seed", rendered)
            self.assertIn("does **not** retrain models", rendered)
            self.assertNotIn("agent-secret-token-123", rendered)
            self.assertNotIn("sentiment", rendered.lower())
            self.assertNotIn("log_loss", rendered.lower())
            self.assertNotIn("precision_weighted", rendered.lower())
            self.assertNotIn("Live ML Triage", rendered)

            charts = at.get("plotly_chart")
            self.assertEqual(len(charts), 4)
            cat_metric_spec = json.loads(charts[0].proto.spec)
            cat_cm_spec = json.loads(charts[1].proto.spec)
            prio_metric_spec = json.loads(charts[2].proto.spec)
            prio_cm_spec = json.loads(charts[3].proto.spec)

            self.assertEqual(cat_metric_spec["data"][0]["type"], "bar")
            self.assertEqual(prio_metric_spec["data"][0]["type"], "bar")
            self.assertEqual(cat_cm_spec["data"][0]["type"], "heatmap")
            self.assertIn("LogisticRegression", cat_cm_spec["layout"]["title"]["text"])
            self.assertEqual(prio_cm_spec["data"][0]["type"], "heatmap")
            self.assertIn("CalibratedLinearSVC", prio_cm_spec["layout"]["title"]["text"])

            # Default selectbox choices correspond to best models
            self.assertEqual(at.selectbox[0].value, "LogisticRegression")
            self.assertEqual(at.selectbox[1].value, "CalibratedLinearSVC")

            # Unrelated rerun and switching Confusion Matrix model MUST use session cache (0 new API calls)
            at.run()
            self.assertEqual(len(state_box["calls"]), 1)

            at.selectbox[0].set_value("RandomForest").run()
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(state_box["calls"]), 1)
            updated_cat_cm_spec = json.loads(at.get("plotly_chart")[1].proto.spec)
            self.assertIn("RandomForest", updated_cat_cm_spec["layout"]["title"]["text"])

            # Explicit Refresh Benchmarks button reloads persisted benchmarks from backend
            state_box["payload"] = _build_four_model_payload(
                best_cat="MultinomialNB",
                best_prio="RandomForest",
            )
            at.button[0].click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(state_box["calls"]), 2)
            self.assertIn(
                "Selected Best Category Model: **MultinomialNB**",
                self._all_rendered_text(at),
            )

            # Confirm POST /api/v1/ml/predict was never called
            self.assertFalse(any(p == "/api/v1/ml/predict" for _, p, _ in state_box["calls"]))

    def test_supervisor_access_and_sign_out_clears_benchmark_cache(self):
        state_box = {"calls": [], "payload": _build_four_model_payload()}
        factory = self._build_factory(state_box)

        with patch("src.ui.components.model_benchmarks.get_api_client", side_effect=factory):
            at = AppTest.from_string(_BENCHMARKS_HARNESS)
            at.session_state["ui_is_authenticated"] = True
            at.session_state["ui_role"] = ROLE_SUPERVISOR
            at.session_state["ui_api_key"] = "sup-secret-token-456"
            at.run()

            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(state_box["calls"]), 1)
            self.assertEqual(len(at.dataframe), 2)
            self.assertEqual(len(at.get("plotly_chart")), 4)
            self.assertIn("_benchmarks_payload_cache", at.session_state)

            # Verify Step 7.5.1 sign_out_staff wipes cached benchmarks & transient keys
            snapshot = dict(at.session_state._state.filtered_state)
            self.assertIn("_benchmarks_payload_cache", snapshot)
            self.assertIn("benchmarks_selected_model_category", snapshot)
            cleaned = sign_out_staff(snapshot)
            self.assertNotIn("_benchmarks_payload_cache", cleaned)
            self.assertNotIn("benchmarks_selected_model_category", cleaned)
            self.assertFalse(cleaned["ui_is_authenticated"])

            # Verify live Streamlit st.session_state sign-out + rerun isolation
            signout_harness = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
import streamlit as st
from src.ui.components.model_benchmarks import render_model_benchmarks_view
from src.ui.state import sign_out_staff
if st.button("Simulate Sign Out", key="_test_sign_out"):
    sign_out_staff()
render_model_benchmarks_view()
"""
            at_out = AppTest.from_string(signout_harness)
            at_out.session_state["ui_is_authenticated"] = True
            at_out.session_state["ui_role"] = ROLE_SUPERVISOR
            at_out.session_state["ui_api_key"] = "sup-secret-token-456"
            at_out.run()
            self.assertEqual(len(state_box["calls"]), 2)
            self.assertIn("_benchmarks_payload_cache", at_out.session_state)

            at_out.button[0].click().run()
            self.assertEqual(len(at_out.exception), 0)
            self.assertFalse(at_out.session_state["ui_is_authenticated"])
            self.assertNotIn("_benchmarks_payload_cache", at_out.session_state)
            # Re-running while signed out triggers 0 additional API calls
            at_out.run()
            self.assertEqual(len(state_box["calls"]), 2)
            self.assertIn("Staff authentication is required", self._all_rendered_text(at_out))

    def test_empty_benchmarks_and_missing_or_invalid_confusion_matrix(self):
        # 1. Completely empty benchmark payload
        state_box = {
            "calls": [],
            "payload": {"category_models": [], "priority_models": [], "best_models": {}},
        }
        factory = self._build_factory(state_box)
        with patch("src.ui.components.model_benchmarks.get_api_client", side_effect=factory):
            at = AppTest.from_string(_BENCHMARKS_HARNESS)
            at.session_state["ui_is_authenticated"] = True
            at.session_state["ui_role"] = ROLE_AGENT
            at.session_state["ui_api_key"] = "agent-key"
            at.run()

            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(at.dataframe), 0)
            self.assertEqual(len(at.get("plotly_chart")), 0)
            rendered = self._all_rendered_text(at)
            self.assertIn("No category model benchmark records found", rendered)
            self.assertIn("No priority model benchmark records found", rendered)

        # 2. Missing confusion matrix on Category model & mismatched matrix on Priority
        partial_payload = _build_four_model_payload()
        partial_payload["category_models"][0]["confusion_matrix"] = None
        partial_payload["priority_models"] = [
            {
                "id": 99,
                "task_name": "priority",
                "model_name": "LogisticRegression",
                "accuracy": 0.95,
                "precision_macro": 0.94,
                "recall_macro": 0.93,
                "f1_macro": 0.935,
                "confusion_matrix": {"labels": ["HIGH", "LOW"], "matrix": [[10, 1]]},
                "is_best_model": True,
                "trained_at": "2026-11-30T14:24:00+00:00",
            }
        ]
        partial_payload["best_models"]["priority"] = partial_payload["priority_models"][0]

        state_box_partial = {"calls": [], "payload": partial_payload}
        factory_partial = self._build_factory(state_box_partial)
        with patch("src.ui.components.model_benchmarks.get_api_client", side_effect=factory_partial):
            at2 = AppTest.from_string(_BENCHMARKS_HARNESS)
            at2.session_state["ui_is_authenticated"] = True
            at2.session_state["ui_role"] = ROLE_AGENT
            at2.session_state["ui_api_key"] = "agent-key"
            at2.run()

            self.assertEqual(len(at2.exception), 0)
            self.assertEqual(len(at2.dataframe), 2)
            self.assertEqual(len(at2.warning), 2)
            warning_text = "\n".join(str(w.value) for w in at2.warning)
            self.assertIn("No confusion matrix data available", warning_text)
            self.assertIn("does not match label count", warning_text)

    def test_error_handling_401_403_500_and_connection_error(self):
        error_cases = [
            ({"status_code": 401}, "401"),
            ({"status_code": 403}, "403"),
            ({"status_code": 500}, "Backend server error (500)"),
            ({"connect_error": True}, "Unable to reach FastAPI backend"),
        ]
        for flags, expected_text in error_cases:
            with self.subTest(expected_text=expected_text):
                state_box = {"calls": [], **flags}
                factory = self._build_factory(state_box)
                with patch("src.ui.components.model_benchmarks.get_api_client", side_effect=factory):
                    at = AppTest.from_string(_BENCHMARKS_HARNESS)
                    at.session_state["ui_is_authenticated"] = True
                    at.session_state["ui_role"] = ROLE_AGENT
                    at.session_state["ui_api_key"] = "secret-key-never-echoed"
                    at.run()

                self.assertEqual(len(at.exception), 0)
                rendered = self._all_rendered_text(at)
                self.assertIn(expected_text, rendered)
                self.assertNotIn("secret-key-never-echoed", rendered)
                self.assertEqual(len(at.dataframe), 0)
                self.assertEqual(len(at.get("plotly_chart")), 0)

    def test_adr0006_import_isolation_in_clean_subprocess(self):
        script = "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {str(ROOT)!r})",
                "import src.ui.components.model_benchmarks",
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
                "assert not leaks, f'ADR 0006 isolation violated: {leaks}'",
                "print('MODEL_BENCHMARKS_ISOLATION_OK')",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("MODEL_BENCHMARKS_ISOLATION_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
