"""Unit tests for src/services/routing_service.py (Phase 4 Step 4.1 & 4.3)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.services.routing_service import (
    Department,
    SLAStatus,
    TicketPriority,
    assign_department,
    assign_priority,
    calculate_sla_deadlines,
    evaluate_sla_status,
    get_sla_durations,
    route_ticket,
    should_require_human_review,
    validate_priority_override,
)


class TestRoutingService(unittest.TestCase):
    def test_category_to_department_mappings(self):
        expected = {
            "PAYMENT": Department.PAYMENTS,
            "REFUND": Department.PAYMENTS,
            "DELIVERY": Department.LOGISTICS,
            "CANCELLATION": Department.LOGISTICS,
            "ACCOUNT": Department.ACCOUNTS,
            "TECHNICAL": Department.TECHNICAL,
        }
        for category, expected_dept in expected.items():
            with self.subTest(category=category):
                self.assertEqual(
                    assign_department(category, category_confidence=0.90),
                    expected_dept,
                )
                self.assertEqual(
                    assign_department(f"  {category.lower()} ", category_confidence=0.65),
                    expected_dept,
                )

        # Unknown or blank category falls back safely to TECHNICAL
        self.assertEqual(assign_department("UNKNOWN_CAT", category_confidence=0.95), Department.TECHNICAL)
        self.assertEqual(assign_department("   ", category_confidence=0.95), Department.TECHNICAL)

    def test_confidence_boundaries_and_missing_confidence_fail_closed(self):
        # Exact 0.65 passes; 0.6499 fails closed
        self.assertFalse(should_require_human_review(0.65, 0.65))
        self.assertTrue(should_require_human_review(0.6499, 0.90))
        self.assertTrue(should_require_human_review(0.90, 0.6499))

        # Missing (None) confidence fails closed
        self.assertTrue(should_require_human_review(None, 0.90))
        self.assertTrue(should_require_human_review(0.90, None))
        self.assertEqual(assign_department("PAYMENT", category_confidence=None), Department.TECHNICAL)

        missing_cat = route_ticket(
            category="PAYMENT",
            predicted_priority="HIGH",
            category_confidence=None,
            priority_confidence=0.95,
        )
        self.assertEqual(missing_cat["department"], Department.TECHNICAL)
        self.assertEqual(missing_cat["priority"], TicketPriority.HIGH)
        self.assertTrue(missing_cat["requires_human_review"])

        # Low category confidence + high priority confidence (CS-10044 pattern):
        # department falls back to TECHNICAL, while priority keeps CRITICAL (1h/4h SLA)
        cs_10044_like = route_ticket(
            category="PAYMENT",
            predicted_priority="CRITICAL",
            category_confidence=0.6422,
            priority_confidence=0.8088,
        )
        self.assertEqual(cs_10044_like["department"], Department.TECHNICAL)
        self.assertEqual(cs_10044_like["priority"], TicketPriority.CRITICAL)
        self.assertTrue(cs_10044_like["requires_human_review"])
        self.assertEqual(cs_10044_like["response_hours"], 1)
        self.assertEqual(cs_10044_like["resolution_hours"], 4)

        # High category confidence + low priority confidence preserves department, falls back to MEDIUM
        low_prio = route_ticket(
            category="REFUND",
            predicted_priority="CRITICAL",
            category_confidence=0.92,
            priority_confidence=0.50,
        )
        self.assertEqual(low_prio["department"], Department.PAYMENTS)
        self.assertEqual(low_prio["priority"], TicketPriority.MEDIUM)
        self.assertTrue(low_prio["requires_human_review"])

        # Both category and priority confidence below threshold fall back to TECHNICAL + MEDIUM
        both_low = route_ticket(
            category="PAYMENT",
            predicted_priority="CRITICAL",
            category_confidence=0.60,
            priority_confidence=0.60,
        )
        self.assertEqual(both_low["department"], Department.TECHNICAL)
        self.assertEqual(both_low["priority"], TicketPriority.MEDIUM)
        self.assertTrue(both_low["requires_human_review"])

    def test_invalid_inputs_and_thresholds_raise_value_error(self):
        for bad_threshold in [-0.1, 1.01, float("nan"), float("inf"), True, "0.65"]:
            with self.subTest(bad_threshold=bad_threshold):
                with self.assertRaises(ValueError):
                    should_require_human_review(0.9, 0.9, confidence_threshold=bad_threshold)

        for bad_prob in [-0.01, 1.5, float("nan"), float("inf"), False]:
            with self.subTest(bad_prob=bad_prob):
                with self.assertRaises(ValueError):
                    assign_department("PAYMENT", category_confidence=bad_prob)

        # High confidence requires valid predicted_priority when no override is supplied
        for bad_prio in [None, "", "URGENT", 123]:
            with self.subTest(bad_prio=bad_prio):
                with self.assertRaises(ValueError):
                    assign_priority(
                        predicted_priority=bad_prio,
                        category_confidence=0.90,
                        priority_confidence=0.90,
                    )

    def test_priority_override_validation_and_precedence(self):
        self.assertEqual(validate_priority_override(" critical "), TicketPriority.CRITICAL)
        self.assertIsNone(validate_priority_override(None))

        with self.assertRaises(ValueError):
            validate_priority_override("P0")

        # Supervisor override takes precedence even if confidence is low, while human review stays True
        res = route_ticket(
            category="PAYMENT",
            predicted_priority="LOW",
            category_confidence=0.40,
            priority_confidence=0.40,
            priority_override="HIGH",
        )
        self.assertEqual(res["department"], Department.TECHNICAL)
        self.assertEqual(res["priority"], TicketPriority.HIGH)
        self.assertTrue(res["requires_human_review"])

    def test_sla_policies_and_utc_normalization(self):
        expected_hours = {
            TicketPriority.CRITICAL: (1, 4),
            TicketPriority.HIGH: (4, 12),
            TicketPriority.MEDIUM: (12, 24),
            TicketPriority.LOW: (24, 48),
        }
        ist = timezone(timedelta(hours=5, minutes=30))
        created_ist = datetime(2026, 12, 1, 15, 30, tzinfo=ist)  # 10:00 UTC
        created_naive = datetime(2026, 12, 1, 10, 0)  # normalized to 10:00 UTC

        for prio, (resp_h, res_h) in expected_hours.items():
            with self.subTest(priority=prio):
                durations = get_sla_durations(prio)
                self.assertEqual(durations["response_hours"], resp_h)
                self.assertEqual(durations["resolution_hours"], res_h)

                d_ist = calculate_sla_deadlines(prio, created_ist)
                d_naive = calculate_sla_deadlines(prio, created_naive)
                self.assertEqual(d_ist["sla_response_deadline"].tzinfo, timezone.utc)
                self.assertEqual(d_ist["sla_response_deadline"], d_naive["sla_response_deadline"])
                self.assertEqual(
                    d_ist["sla_resolution_deadline"],
                    datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc) + timedelta(hours=res_h),
                )

    def test_sla_status_transitions_and_permanent_breach_preservation(self):
        created = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
        deadlines = calculate_sla_deadlines(TicketPriority.HIGH, created)  # Resp: +4h, Res: +12h
        resp_dl = deadlines["sla_response_deadline"]
        res_dl = deadlines["sla_resolution_deadline"]

        # Unresponded at +2h (50% of 4h resp, 16.7% of 12h res) -> ON_TRACK
        eval_early = evaluate_sla_status(created, resp_dl, res_dl, now=created + timedelta(hours=2))
        self.assertEqual(eval_early["response_sla_status"], SLAStatus.ON_TRACK)
        self.assertEqual(eval_early["resolution_sla_status"], SLAStatus.ON_TRACK)
        self.assertEqual(eval_early["sla_status"], SLAStatus.ON_TRACK)

        # Unresponded at +3h (75% of 4h resp) -> APPROACHING_DEADLINE drives queue status
        eval_warn = evaluate_sla_status(created, resp_dl, res_dl, now=created + timedelta(hours=3))
        self.assertEqual(eval_warn["response_sla_status"], SLAStatus.APPROACHING_DEADLINE)
        self.assertEqual(eval_warn["resolution_sla_status"], SLAStatus.ON_TRACK)
        self.assertEqual(eval_warn["sla_status"], SLAStatus.APPROACHING_DEADLINE)

        # Late response at +5h (after 4h deadline) permanently freezes Response SLA as BREACHED
        late_resp = created + timedelta(hours=5)
        eval_after_late_resp = evaluate_sla_status(
            created,
            resp_dl,
            res_dl,
            first_responded_at=late_resp,
            now=created + timedelta(hours=6),
        )
        self.assertTrue(eval_after_late_resp["response_sla_frozen"])
        self.assertTrue(eval_after_late_resp["response_sla_breached"])
        self.assertEqual(eval_after_late_resp["response_sla_status"], SLAStatus.BREACHED)
        # Resolution SLA is at 6h/12h = 0.50 -> active queue now tracks Resolution SLA (ON_TRACK)
        self.assertEqual(eval_after_late_resp["resolution_sla_status"], SLAStatus.ON_TRACK)
        self.assertEqual(eval_after_late_resp["sla_status"], SLAStatus.ON_TRACK)

        # Even after resolution before 12h (at +8h) and querying much later (+48h),
        # Response SLA remains historically BREACHED and Resolution SLA stays frozen ON_TRACK.
        eval_resolved = evaluate_sla_status(
            created,
            resp_dl,
            res_dl,
            first_responded_at=late_resp,
            resolved_at=created + timedelta(hours=8),
            now=created + timedelta(hours=48),
        )
        self.assertTrue(eval_resolved["response_sla_frozen"])
        self.assertTrue(eval_resolved["response_sla_breached"])
        self.assertEqual(eval_resolved["response_sla_status"], SLAStatus.BREACHED)
        self.assertTrue(eval_resolved["resolution_sla_frozen"])
        self.assertFalse(eval_resolved["resolution_sla_breached"])
        self.assertEqual(eval_resolved["resolution_sla_status"], SLAStatus.ON_TRACK)
        self.assertEqual(eval_resolved["sla_status"], SLAStatus.ON_TRACK)


if __name__ == "__main__":
    unittest.main(verbosity=2)
