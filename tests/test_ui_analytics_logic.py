"""Unit tests for pure ML benchmark & analytics logic and Step 7.5.1 session cleanup."""

from pathlib import Path
import subprocess
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.components.analytics_logic import (
    PRIORITY_ORDER,
    SLA_STATUS_ORDER,
    build_benchmark_comparison_df,
    build_benchmark_metric_figure,
    build_category_distribution_figure,
    build_confusion_matrix_figure,
    build_department_distribution_figure,
    build_mttr_by_category_figure,
    build_mttr_by_department_figure,
    build_priority_distribution_figure,
    build_sla_health_figure,
    build_status_distribution_figure,
    get_best_benchmark_model,
    normalize_benchmark_rows,
    normalize_confusion_matrix,
    prepare_distribution_series,
    prepare_mttr_series,
    prepare_operational_analytics_summary,
    prepare_sla_health_series,
)
from src.ui.state import (
    ROLE_AGENT,
    ROLE_SUPERVISOR,
    set_ticket_draft,
    sign_out_staff,
    update_api_base_url,
)


def _sample_benchmark_payload() -> dict:
    return {
        "category_models": [
            {
                "id": 2,
                "task_name": "category",
                "model_name": "MultinomialNB",
                "accuracy": 0.945,
                "precision_macro": 0.941,
                "recall_macro": 0.939,
                "f1_macro": 0.94,
                "confusion_matrix": {
                    "labels": ["PAYMENT", "DELIVERY"],
                    "matrix": [[90, 5], [6, 99]],
                },
                "is_best_model": False,
                "trained_at": "2026-11-30T14:24:00+00:00",
            },
            {
                "id": 1,
                "task_name": "category",
                "model_name": "LogisticRegression",
                "accuracy": 0.98,
                "precision_macro": 0.979,
                "recall_macro": 0.981,
                "f1_macro": 0.98,
                "confusion_matrix": {
                    "labels": ["PAYMENT", "DELIVERY"],
                    "matrix": [[94, 1], [3, 102]],
                },
                "is_best_model": True,
                "trained_at": "2026-11-30T14:24:00+00:00",
            },
        ],
        "priority_models": [
            {
                "id": 3,
                "task_name": "priority",
                "model_name": "CalibratedLinearSVC",
                "accuracy": 0.955,
                "precision_macro": 0.958,
                "recall_macro": 0.951,
                "f1_macro": 0.954,
                "confusion_matrix": {
                    "labels": ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                    "matrix": [
                        [25, 2, 0, 0],
                        [1, 45, 2, 0],
                        [0, 2, 50, 1],
                        [0, 0, 2, 30],
                    ],
                },
                "is_best_model": False,
                "trained_at": "2026-11-30T14:24:00+00:00",
            },
            {
                "id": 4,
                "task_name": "priority",
                "model_name": "RandomForest",
                "accuracy": 0.94,
                "precision_macro": 0.942,
                "recall_macro": 0.938,
                "f1_macro": 0.939,
                "confusion_matrix": {
                    "labels": ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                    "matrix": [
                        [24, 3, 0, 0],
                        [2, 43, 3, 0],
                        [0, 3, 49, 1],
                        [0, 0, 3, 29],
                    ],
                },
                "is_best_model": False,
                "trained_at": "2026-11-30T14:24:00+00:00",
            },
        ],
        "best_models": {
            "priority": {
                "id": 3,
                "task_name": "priority",
                "model_name": "CalibratedLinearSVC",
                "accuracy": 0.955,
                "precision_macro": 0.958,
                "recall_macro": 0.951,
                "f1_macro": 0.954,
                "confusion_matrix": {
                    "labels": ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                    "matrix": [
                        [25, 2, 0, 0],
                        [1, 45, 2, 0],
                        [0, 2, 50, 1],
                        [0, 0, 2, 30],
                    ],
                },
                "is_best_model": True,
                "trained_at": "2026-11-30T14:24:00+00:00",
            }
        },
    }


class TestBenchmarkLogic(unittest.TestCase):
    def test_benchmark_normalization_and_best_model_selection(self):
        payload = _sample_benchmark_payload()
        cat_rows = normalize_benchmark_rows(payload, "category")
        self.assertEqual([r["model_name"] for r in cat_rows], ["LogisticRegression", "MultinomialNB"])
        self.assertTrue(cat_rows[0]["is_best_model"])
        self.assertEqual(cat_rows[0]["trained_at_display"], "2026-11-30 14:24 UTC")

        # best_models fallback marks CalibratedLinearSVC as selected even if row flag was False
        best_prio = get_best_benchmark_model(payload, "priority")
        self.assertIsNotNone(best_prio)
        self.assertEqual(best_prio["model_name"], "CalibratedLinearSVC")
        self.assertTrue(best_prio["is_best_model"])

        df = build_benchmark_comparison_df(cat_rows)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(
            list(df.columns),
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
        self.assertEqual(df.iloc[0]["Best Model"], "Selected Best")
        self.assertEqual(df.iloc[1]["Best Model"], "Candidate")
        self.assertFalse(any("sentiment" in c.lower() for c in df.columns))

    def test_benchmark_metric_figure_traces_and_non_finite_safety(self):
        rows = normalize_benchmark_rows(
            {
                "category_models": [
                    {
                        "model_name": "LogisticRegression",
                        "accuracy": float("nan"),
                        "precision_macro": float("inf"),
                        "recall_macro": 0.92,
                        "f1_macro": True,  # bool must be rejected
                        "is_best_model": True,
                        "trained_at": "invalid-date",
                    },
                    {
                        "model_name": "BrokenModel",
                        "accuracy": -0.2,
                        "precision_macro": 1.5,
                        "recall_macro": None,
                        "f1_macro": float("-inf"),
                    },
                ]
            },
            "category",
        )
        self.assertIsNone(rows[0]["accuracy"])
        self.assertIsNone(rows[0]["precision_macro"])
        self.assertEqual(rows[0]["recall_macro"], 0.92)
        self.assertIsNone(rows[0]["f1_macro"])
        self.assertEqual(rows[0]["trained_at_display"], "N/A")
        self.assertIsNone(rows[1]["accuracy"])
        self.assertIsNone(rows[1]["precision_macro"])

        fig = build_benchmark_metric_figure(rows, task_name="category")
        self.assertEqual(len(fig.data), 4)
        self.assertEqual(list(fig.data[0].x), ["LogisticRegression ★"])
        self.assertEqual(fig.data[2].y[0], 0.92)

        empty_fig = build_benchmark_metric_figure([], task_name="priority")
        self.assertEqual(len(empty_fig.data), 0)
        self.assertIn("No valid benchmark", empty_fig.layout.annotations[0].text)

    def test_confusion_matrix_normalization_and_mismatch_handling(self):
        valid = normalize_confusion_matrix(
            {"labels": ["payment", "delivery"], "matrix": [[18, 2], [4, 16]]}
        )
        self.assertTrue(valid["valid"])
        self.assertEqual(valid["labels"], ["PAYMENT", "DELIVERY"])
        self.assertEqual(valid["total_samples"], 40)
        self.assertEqual(valid["row_percentages"], [[90.0, 10.0], [20.0, 80.0]])

        fig = build_confusion_matrix_figure(
            valid,
            model_name="LogisticRegression",
            task_name="category",
        )
        self.assertEqual(len(fig.data), 1)
        self.assertEqual(list(fig.data[0].x), ["PAYMENT", "DELIVERY"])
        self.assertEqual(list(fig.data[0].y), ["PAYMENT", "DELIVERY"])
        self.assertEqual(fig.data[0].z.tolist() if hasattr(fig.data[0].z, "tolist") else list(fig.data[0].z), [[18, 2], [4, 16]])
        self.assertEqual(fig.layout.yaxis.autorange, "reversed")

        mismatch_cases = [
            None,
            {},
            {"labels": ["A", "B"], "matrix": [[1, 0]]},
            {"labels": ["A", "B"], "matrix": [[1, 0], [0]]},
            {"labels": ["A", "B"], "matrix": [[1, float("nan")], [0, 2]]},
            {"labels": ["A", "B"], "matrix": [[1, -1], [0, 2]]},
            {"labels": ["A", "B"], "matrix": [[True, 0], [0, 2]]},
        ]
        for bad_cm in mismatch_cases:
            with self.subTest(bad_cm=bad_cm):
                norm = normalize_confusion_matrix(bad_cm)
                self.assertFalse(norm["valid"])
                bad_fig = build_confusion_matrix_figure(bad_cm, model_name="M", task_name="category")
                self.assertEqual(len(bad_fig.data), 0)
                self.assertTrue(bool(bad_fig.layout.annotations[0].text))

    def test_no_sentiment_benchmark_task_permitted(self):
        with self.assertRaises(ValueError):
            normalize_benchmark_rows({}, "sentiment")
        with self.assertRaises(ValueError):
            build_benchmark_metric_figure([], task_name="sentiment")
        with self.assertRaises(ValueError):
            build_confusion_matrix_figure(None, model_name="M", task_name="sentiment")


class TestOperationalAnalyticsLogic(unittest.TestCase):
    def test_priority_ordering_and_distribution_normalization(self):
        # Input intentionally shuffled, missing HIGH, mixed case, and invalid/non-finite entries
        raw_priority = {
            "low": 5,
            " medium ": 10,
            "critical": 2,
            "bad_nan": float("nan"),
            "bad_neg": -3,
            "bad_bool": True,
        }
        fig = build_priority_distribution_figure(raw_priority)
        self.assertEqual(len(fig.data), 1)
        self.assertEqual(tuple(fig.data[0].x), PRIORITY_ORDER)
        self.assertEqual(list(fig.data[0].y), [2, 0, 10, 5])

        dist = prepare_distribution_series({" payment ": 4, "PAYMENT": 6, "refund": 10})
        self.assertEqual(
            dist,
            [
                {"label": "PAYMENT", "count": 10, "percentage": 50.0},
                {"label": "REFUND", "count": 10, "percentage": 50.0},
            ],
        )

        cat_fig = build_category_distribution_figure({"PAYMENT": 8, "DELIVERY": 4})
        dept_fig = build_department_distribution_figure({"PAYMENTS": 8, "LOGISTICS": 4})
        status_fig = build_status_distribution_figure({"RESOLVED": 5, "OPEN": 7})
        self.assertEqual(list(cat_fig.data[0].x), ["PAYMENT", "DELIVERY"])
        self.assertEqual(list(dept_fig.data[0].x), ["PAYMENTS", "LOGISTICS"])
        self.assertEqual(list(status_fig.data[0].x), ["OPEN", "RESOLVED"])

    def test_sla_health_mapping_and_empty_states(self):
        sla_series = prepare_sla_health_series(
            {"BREACHED": 2, "approaching": 3, "ON_TRACK": 15, "bad": float("inf")}
        )
        self.assertEqual([item["status"] for item in sla_series], list(SLA_STATUS_ORDER))
        self.assertEqual([item["count"] for item in sla_series], [15, 3, 2])
        self.assertEqual([item["percentage"] for item in sla_series], [75.0, 15.0, 10.0])

        sla_fig = build_sla_health_figure({"ON_TRACK": 6, "APPROACHING_DEADLINE": 2, "BREACHED": 2})
        self.assertEqual(len(sla_fig.data), 1)
        self.assertEqual(list(sla_fig.data[0].x), ["On Track", "Approaching Deadline", "Breached"])
        self.assertEqual(list(sla_fig.data[0].y), [6, 2, 2])

        empty_sla = build_sla_health_figure({"ON_TRACK": 0, "APPROACHING_DEADLINE": 0, "BREACHED": 0})
        self.assertEqual(len(empty_sla.data), 0)

    def test_mttr_data_and_reference_line(self):
        mttr_cat_fig = build_mttr_by_category_figure(
            {"PAYMENT": 2.5, "delivery": 6.25, "bad": float("nan"), "neg": -1.0},
            overall_mttr_hours=4.375,
        )
        self.assertEqual(len(mttr_cat_fig.data), 1)
        self.assertEqual(list(mttr_cat_fig.data[0].x), ["DELIVERY", "PAYMENT"])
        self.assertEqual(list(mttr_cat_fig.data[0].y), [6.25, 2.5])
        self.assertGreaterEqual(len(mttr_cat_fig.layout.shapes), 1)
        self.assertIn("Overall Avg: 4.38 hrs", mttr_cat_fig.layout.annotations[0].text)

        mttr_dept_fig = build_mttr_by_department_figure({}, overall_mttr_hours=None)
        self.assertEqual(len(mttr_dept_fig.data), 0)
        self.assertIn("No resolved tickets", mttr_dept_fig.layout.annotations[0].text)

        mttr_series = prepare_mttr_series({"ACCOUNTS": 3.1}, overall_mttr_hours=float("inf"))
        self.assertIsNone(mttr_series["overall_mttr_hours"])

    def test_operational_summary_excludes_sentiment_and_handles_empty(self):
        normalized = prepare_operational_analytics_summary(
            {
                "total_tickets": 10,
                "open_tickets": 4,
                "high_critical_open": 2,
                "live_sla_counts": {"ON_TRACK": 8, "APPROACHING_DEADLINE": 1, "BREACHED": 1},
                "by_category": {"PAYMENT": 6, "TECHNICAL": 4},
                "by_priority": {"HIGH": 5, "LOW": 5},
                "by_department": {"PAYMENTS": 6, "TECHNICAL": 4},
                "by_status": {"OPEN": 4, "RESOLVED": 6},
                "by_sentiment": {"NEGATIVE": 9},  # must be ignored
                "mttr_hours": 3.5,
                "mttr_by_category": {"PAYMENT": 3.0, "TECHNICAL": 4.0},
                "mttr_by_department": {"PAYMENTS": 3.0, "TECHNICAL": 4.0},
            }
        )
        self.assertTrue(normalized["has_tickets"])
        self.assertTrue(normalized["has_resolved_mttr"])
        self.assertFalse(any("sentiment" in k.lower() for k in normalized.keys()))

        empty_norm = prepare_operational_analytics_summary(None)
        self.assertFalse(empty_norm["has_tickets"])
        self.assertFalse(empty_norm["has_resolved_mttr"])
        self.assertIsNone(empty_norm["mttr_hours"])


class TestStep751SignOutAndIsolation(unittest.TestCase):
    def test_sign_out_clears_benchmark_and_analytics_caches_preserving_base_url(self):
        state: dict = {}
        update_api_base_url("https://api.example.com/", state=state)
        state["ui_is_authenticated"] = True
        state["ui_role"] = ROLE_SUPERVISOR
        state["ui_api_key"] = "sup-secret-999"
        state["_benchmarks_cache"] = {"category_models": [{"model_name": "LogisticRegression"}]}
        state["benchmarks_selected_task"] = "category"
        state["ui_ml_benchmarks_payload"] = {"best_models": {}}
        state["_analytics_summary_cache"] = {"total_tickets": 10}
        state["analytics_chart_mode"] = "bar"
        state["ui_operational_analytics_cache"] = {"open_tickets": 4}
        state["_workbench_cached"] = True
        set_ticket_draft("CS-10001", "Draft reply", state=state)

        sign_out_staff(state=state)
        self.assertEqual(state["ui_api_base_url"], "https://api.example.com")
        self.assertFalse(state["ui_is_authenticated"])
        self.assertEqual(state["ui_role"], ROLE_AGENT)
        self.assertEqual(state["ui_api_key"], "")
        self.assertEqual(state["ui_llm_drafts"], {})
        for cleared_key in (
            "_benchmarks_cache",
            "benchmarks_selected_task",
            "ui_ml_benchmarks_payload",
            "_analytics_summary_cache",
            "analytics_chart_mode",
            "ui_operational_analytics_cache",
            "_workbench_cached",
        ):
            self.assertNotIn(cleared_key, state)

    def test_analytics_logic_isolation_no_streamlit_or_backend_imports(self):
        script = "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {str(ROOT)!r})",
                "import src.ui.components.analytics_logic",
                "forbidden = (",
                "    'streamlit',",
                "    'src.ui.state',",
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
                "    if any(mod == p or mod.startswith(p + '.') for p in forbidden)",
                "]",
                "assert not leaks, f'Isolation violated: {leaks}'",
                "print('ANALYTICS_LOGIC_ISOLATION_OK')",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("ANALYTICS_LOGIC_ISOLATION_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
