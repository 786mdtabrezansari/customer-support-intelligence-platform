"""Unit & integration tests for src/services/prediction_service.py (Phase 4 Step 4.2 & 4.3)."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
import unittest

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.services.prediction_service import PredictionService, get_prediction_service
from src.services.routing_service import Department, SLAStatus, TicketPriority


class _FakeModel:
    def __init__(self, classes, probs):
        self.classes_ = np.array(classes)
        self._probs = probs
        self.calls = 0

    def predict_proba(self, X_vec):
        self.calls += 1
        return np.array([self._probs])


class _SpyVectorizer:
    def __init__(self, fail_transform: bool = False):
        self.transform_calls: list[list[str]] = []
        self._fail = fail_transform

    def transform(self, texts):
        if self._fail:
            raise RuntimeError("Simulated transform failure")
        self.transform_calls.append(list(texts))
        return np.ones((len(texts), 2), dtype=float)


class TestPredictionService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = get_prediction_service()
        cls.service.load_models()

    def test_singleton_and_thread_safe_loading(self):
        with ThreadPoolExecutor(max_workers=6) as pool:
            instances = list(pool.map(lambda _: get_prediction_service(), range(12)))
        self.assertTrue(all(inst is instances[0] for inst in instances))

        fresh = PredictionService()
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda _: fresh.load_models(), range(8)))
        self.assertTrue(fresh._is_loaded)
        self.assertEqual(fresh.confidence_threshold, 0.65)

    def test_load_models_runs_read_only_warmup_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vec_path = tmp_dir / "vec.joblib"
            cat_path = tmp_dir / "cat.joblib"
            prio_path = tmp_dir / "prio.joblib"

            joblib.dump(_SpyVectorizer(), vec_path)
            joblib.dump(_FakeModel(["PAYMENT", "REFUND"], [0.9, 0.1]), cat_path)
            joblib.dump(_FakeModel(["HIGH", "MEDIUM"], [0.8, 0.2]), prio_path)

            svc = PredictionService(
                vectorizer_path=vec_path,
                category_model_path=cat_path,
                priority_model_path=prio_path,
                metadata_path=tmp_dir / "missing_meta.json",
            )
            svc.load_models()
            self.assertTrue(svc._is_loaded)
            self.assertEqual(len(svc.vectorizer.transform_calls), 1)
            self.assertEqual(svc.category_model.calls, 1)
            self.assertEqual(svc.priority_model.calls, 1)

            # Warm-up failure must leave _is_loaded == False
            bad_vec_path = tmp_dir / "bad_vec.joblib"
            joblib.dump(_SpyVectorizer(fail_transform=True), bad_vec_path)
            failing_svc = PredictionService(
                vectorizer_path=bad_vec_path,
                category_model_path=cat_path,
                priority_model_path=prio_path,
                metadata_path=tmp_dir / "missing_meta.json",
            )
            with self.assertRaises(RuntimeError):
                failing_svc.load_models()
            self.assertFalse(failing_svc._is_loaded)

    def test_optional_and_corrupted_metadata_and_missing_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            svc = PredictionService(metadata_path=tmp_dir / "nonexistent_meta.json")
            svc.load_models()
            self.assertTrue(svc._is_loaded)
            self.assertIsNone(svc.metadata)
            self.assertEqual(svc.confidence_threshold, 0.65)

            bad_meta = tmp_dir / "bad_meta.json"
            bad_meta.write_text("{not valid json", encoding="utf-8")
            svc_bad_meta = PredictionService(metadata_path=bad_meta)
            with self.assertRaises(RuntimeError):
                svc_bad_meta.load_models()
            self.assertFalse(svc_bad_meta._is_loaded)

            svc_missing = PredictionService(category_model_path=tmp_dir / "missing.joblib")
            with self.assertRaises(FileNotFoundError):
                svc_missing.load_models()
            self.assertFalse(svc_missing._is_loaded)

            corrupt_file = tmp_dir / "corrupt.joblib"
            corrupt_file.write_bytes(b"corrupted-binary-payload")
            svc_corrupt = PredictionService(priority_model_path=corrupt_file)
            with self.assertRaises(RuntimeError):
                svc_corrupt.load_models()
            self.assertFalse(svc_corrupt._is_loaded)

    def test_probability_validation_including_sum_tolerance(self):
        svc = self.service
        X_vec = svc.vectorizer.transform(["payment double charge"])

        m_ok = _FakeModel(["PAYMENT", "REFUND"], [0.900001, 0.1])
        lbl, conf = svc._extract_top_prediction(m_ok, X_vec, "Test")
        self.assertEqual(lbl, "PAYMENT")
        self.assertEqual(conf, 0.9)

        bad_cases = [
            ("not summing to 1.0", [0.40, 0.40]),
            ("exceeding 1.0 sum", [0.75, 0.40]),
            ("NaN", [float("nan"), 0.5]),
            ("inf", [float("inf"), 0.0]),
            ("negative", [-0.1, 1.1]),
            ("element > 1.0", [1.2, -0.2]),
        ]
        for desc, probs in bad_cases:
            with self.subTest(desc=desc):
                bad_model = _FakeModel(["A", "B"], probs)
                with self.assertRaises(RuntimeError):
                    svc._extract_top_prediction(bad_model, X_vec, "Test")

    def test_empty_and_punctuation_only_input_raises_value_error(self):
        for bad_kwargs in [
            {"text": ""},
            {"text": "   \n\t  "},
            {"text": "!!! ??? ---"},
            {"subject": "   ", "description": None},
            {},
        ]:
            with self.subTest(kwargs=bad_kwargs):
                with self.assertRaises(ValueError):
                    self.service.predict(**bad_kwargs)

    def test_end_to_end_real_tickets_routing_and_latency(self):
        # Use a dedicated loaded instance so Call 1 directly verifies post-warmup first-call latency
        fresh_svc = PredictionService()
        fresh_svc.load_models()

        samples = [
            (
                "Charged twice ORD-88123",
                "I was charged ₹2,499 twice on my Visa card for ORD-88123. Need immediate reversal!",
                "PAYMENT",
                Department.PAYMENTS,
            ),
            (
                "Parcel delayed 6 days",
                "My order ORD-51511 is now 6 days past the promised delivery date with BlueDart.",
                "DELIVERY",
                Department.LOGISTICS,
            ),
            (
                "Refund missing after 15 days",
                "My return for ORD-12900 was approved weeks ago, yet $149.00 still hasn't hit my card.",
                "REFUND",
                Department.PAYMENTS,
            ),
            (
                "Account hacked from Delhi",
                "Got a login alert from Delhi and someone changed my password and email.",
                "ACCOUNT",
                Department.ACCOUNTS,
            ),
            (
                "Checkout crashing with HTTP 500",
                "Clicking Place Order throws HTTP 500 and crashes checkout on Chrome on Windows.",
                "TECHNICAL",
                Department.TECHNICAL,
            ),
            (
                "Cancel order ORD-77123 before shipping",
                "Please cancel ORD-77123 before BlueDart collects it from warehouse.",
                "CANCELLATION",
                Department.LOGISTICS,
            ),
        ]

        now = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        for idx, (subj, desc, exp_cat, exp_dept) in enumerate(samples, start=1):
            with self.subTest(call=idx, category=exp_cat):
                res = fresh_svc.predict_and_route(subject=subj, description=desc, created_at=now)
                self.assertEqual(res["predicted_category"], exp_cat)
                self.assertEqual(res["department"], exp_dept)
                self.assertGreaterEqual(res["category_confidence"], 0.65)
                self.assertIsInstance(res["priority"], TicketPriority)
                self.assertEqual(res["sla_status"], SLAStatus.ON_TRACK)
                self.assertEqual(res["response_sla_status"], SLAStatus.ON_TRACK)
                self.assertEqual(res["resolution_sla_status"], SLAStatus.ON_TRACK)
                self.assertLess(
                    res["latency_ms"],
                    50.0,
                    msg=f"Call {idx} ({exp_cat}) exceeded 50.0 ms: {res['latency_ms']} ms",
                )

    def test_low_confidence_fallback_and_priority_override(self):
        noisy = self.service.predict_and_route(text="purple banana moon xylophone elephant zebra")
        self.assertTrue(noisy["requires_human_review"])
        self.assertEqual(noisy["department"], Department.TECHNICAL)
        self.assertEqual(noisy["priority"], TicketPriority.MEDIUM)

        overridden = self.service.predict_and_route(
            subject="General question",
            description="Do you offer pickup locker drop-off for small items?",
            priority_override="CRITICAL",
        )
        self.assertEqual(overridden["priority"], TicketPriority.CRITICAL)
        self.assertEqual(overridden["response_hours"], 1)
        self.assertEqual(overridden["resolution_hours"], 4)

        with self.assertRaises(ValueError):
            self.service.predict_and_route(text="Double charge on card", priority_override="URGENT")


if __name__ == "__main__":
    unittest.main(verbosity=2)
