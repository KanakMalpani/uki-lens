"""Synthetic reports and mocked loopback only."""
import json
import unittest
from unittest.mock import call, patch

from eval import temple_benchmark as bench
from tests.test_monitor import report


def run_report(wide, cost=3, passed=True):
    data = report()
    data.update(wide=wide, profile="economy", hardware="simulated", projected_usd_per_hour=2,
                inr_per_usd=90, total_seconds=cost/5, total_paise=cost, trace=[
                    dict(stage="Input and face checks", seconds=.1),
                    dict(stage="Encode three views", seconds=.02)])
    row, = data["results"]
    row.update(asset_cached=wide, seconds=cost/5, paise=cost, passed=passed)
    if passed:
        for v, sign in zip(row["views"][1:], (-1, 1)):
            v.update(yaw=sign*(32 if wide else 24), arm_px=300 if wide else 200)
        data.update(temples={row["pid"]: dict(details=["private", "private"])},
                    face=dict(angles=[v["yaw"] for v in row["views"]]))
    else:
        row.update(reason="private", views=[])
        row.pop("images")
    return 200, data


class TempleBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.post = self.enterContext(patch.object(bench, "_post"))

    def measure(self, *reports):
        self.post.side_effect = list(reports)
        return bench.measure(8776, ",".join(str(i) for i in range(len(reports)//2)), "900000001")

    def test_identical_cases_no_persisted_identifiers_and_increment_is_full_request(self):
        with patch.object(bench, "monotonic", side_effect=[0, 1, 2, 3, 3.8, 4]):
            data = self.measure(run_report(False), run_report(True, 2.4))
        self.assertEqual(self.post.call_args_list, [
            call(8776, "/api/try?sample=0&ids=900000001&profile=economy"),
            call(8776, "/api/try?sample=0&ids=900000001&profile=economy&wide=true")])
        self.assertEqual(data["matched"], 1)
        self.assertEqual(data["serial_deliveries_per_second"], .5)
        self.assertIsNone(data["wide"]["local_38_of_40"])
        self.assertEqual(data["wide"]["catalogue"]["hit"]["count"], 1)
        self.assertEqual(data["normal"]["catalogue"]["miss"]["count"], 1)
        self.assertEqual(data["paired_marginal_delta_paise"]["p50"], -.6)
        self.assertEqual(data["incremental"]["marginal_paise_per_delivery"], 2.4)
        self.assertEqual(data["combined_delivered_seconds"]["maximum"], 1.8)
        self.assertEqual(data["impact_100m"]["added_compute_inr"], 400000)
        self.assertEqual(data["impact_100m"]["combined_compute_inr"], 5400000)
        for side in ("right", "left"):
            self.assertEqual(data[side]["wider_and_larger"], 1)
            self.assertEqual(data[side]["delta_abs_yaw"]["p50"], 8)
            self.assertEqual(data[side]["delta_arm_px"]["p50"], 100)
        for token in ("private", "900000001", "/9j/", "images", "session"):
            self.assertNotIn(token, json.dumps(data, allow_nan=False))

    def test_rejections_cost_money_and_only_real_deliveries_enable_followup(self):
        data = self.measure(run_report(False), run_report(True),
                            run_report(False), run_report(True, 1.8, False),
                            run_report(False, 1.2, False), run_report(True))
        self.assertEqual((data["matched"], data["lost"], data["regained"]), (1, 1, 1))
        self.assertEqual(data["normal"]["loaded_paise_per_delivery"], 6)
        self.assertEqual(data["incremental"]["attempts"], 2)
        self.assertEqual(data["incremental"]["loaded_paise_per_delivery"], 8)
        self.assertEqual(data["impact_100m"]["loaded_paise_per_extra_request"], 4)
        self.assertEqual(data["impact_100m"]["combined_compute_inr"], 6400000)
        self.assertEqual(data["wide"]["failed_indices"], [1])

    def test_two_degree_ui_threshold_requires_both_turns_and_charges_all_fallbacks(self):
        wider = run_report(True)
        views = wider[1]["results"][0]["views"]
        views[1].update(yaw=-26, rim_connected=.94)
        views[2].update(yaw=26)
        wider[1]["face"]["angles"] = [9, -26, 26]
        small = run_report(True)
        small[1]["results"][0]["views"][2].update(yaw=25.9)
        failed = run_report(True, passed=False)
        failed[1]["results"][0]["reason"] = "private The frame outline appears disconnected."
        data = self.measure(run_report(False), wider, run_report(False), small, run_report(False), failed)
        self.assertEqual(data["matched"], 2)
        self.assertEqual(data["both_at_least_two_degrees"], 1)
        self.assertEqual(data["ui_wide_with_both_closeups"], 1)
        self.assertEqual(data["both_arms_larger_and_wider"], 1)
        self.assertEqual(data["insufficient_turn_indices"], [1])
        self.assertEqual(data["loaded_paise_per_ui_wide_delivery"], 15)
        self.assertEqual(data["wide"]["rejections"], [dict(index=2, reasons=["rim_continuity"])])
        self.assertEqual(data["product_declines"][0]["index"], 0)
        self.assertIn("right.rim_connected", data["product_declines"][0]["issues"][0])
        self.assertNotIn("private", json.dumps(data))

    def test_missing_preview_cannot_count_as_a_ui_delivery(self):
        wide = run_report(True)
        del wide[1]["temples"]
        data = self.measure(run_report(False), wide)
        self.assertEqual(data["both_at_least_two_degrees"], 1)
        self.assertEqual(data["ui_wide_deliveries"], 0)
        self.assertEqual(data["missing_preview_indices"], [0])
        self.assertIsNone(data["loaded_paise_per_ui_wide_delivery"])

    def test_partial_evidence_wrong_flag_and_unknown_cost(self):
        for update in (dict(wide=False), dict(total_paise=2), dict(total_seconds=float("nan"))):
            wide = run_report(True)
            wide[1].update(update)
            data = self.measure(run_report(False), wide)
            self.assertEqual(data["lost"], 1)
            self.assertIsNone(data["impact_100m"])
        for failure in ((500, {}), OSError()):
            data = self.measure(run_report(False), failure)
            self.assertEqual(data["wide"]["unpriced"], 1)
            self.assertIsNone(data["wide"]["marginal_paise_per_delivery"])
            self.assertIsNone(data["impact_100m"])
        wide = run_report(True)
        wide[1]["hardware"] = "other"
        with self.assertRaisesRegex(ValueError, "hardware"):
            self.measure(run_report(False), wide)

    def test_timing_and_image_quality_cannot_be_bypassed_by_passed_flag(self):
        for reason, change in (
            ("budget", lambda d, r: d.update(queue_seconds=19.4)),
            ("verification", lambda d, r: r["views"][2].update(arm_px=11)),
            ("verification", lambda d, r: r["views"][1].update(final_cosine=.3)),
            ("jpeg", lambda d, r: r["images"].pop()),
            ("jpeg", lambda d, r: r["images"].__setitem__(0, r["images"][1])),
        ):
            wide = run_report(True)
            change(wide[1], wide[1]["results"][0])
            result = self.measure(run_report(False), wide)
            self.assertEqual(result["wide"]["outcomes"], {reason: 1})
            self.assertEqual(result["matched"], 0)
        with patch.object(bench, "monotonic", side_effect=[0, 0, 1, 2, 22, 22]):
            self.assertEqual(self.measure(run_report(False), run_report(True))["lost"], 1)

    def test_gate_denominator_and_tail(self):
        rows = [bench.Attempt(status="delivered", row={"passed": True}, cost=3)] * 38
        rows += [bench.Attempt(status="rejected", cost=10, stages={bench.STAGES[2]: .4})] * 2
        stats = bench._summary(rows)
        self.assertTrue(stats["local_38_of_40"])
        self.assertEqual(stats["costliest_5pct"]["retries"], 2)
        rows[0] = rows[-1]
        self.assertFalse(bench._summary(rows)["local_38_of_40"])
        self.assertIsNone(bench._summary(rows[:-1])["local_38_of_40"])

    def test_input_bounds(self):
        for options in (dict(sample="0,0"), dict(sample="abc"), dict(pid="1,1"),
                        dict(pid=""), dict(port=0), dict(uptake=1.2),
                        dict(sample=",".join(map(str, range(41))))):
            with self.assertRaises(ValueError):
                bench.measure(**options)
        self.post.assert_not_called()
