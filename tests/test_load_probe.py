from concurrent.futures import ThreadPoolExecutor
import json
import unittest
from unittest.mock import call, patch

from eval import load_probe


class LocalProbeTests(unittest.TestCase):
    def test_counts_every_scheduled_attempt(self):
        with patch.object(load_probe, "sleep"), patch.object(load_probe, "attempt",
                side_effect=[("completed", .8), ("busy",2.), ("failed",.5)]):
            summary = load_probe.measure(8765,"0","123",3,1.)
        self.assertEqual(summary["fraction_delivered"],1/3)
        self.assertEqual(summary["outcomes"],dict(completed=1,busy=1,failed=1))
        self.assertEqual(summary["completed_seconds"]["maximum"],.8)
        self.assertEqual(summary["rows"], [
            dict(schedule_index=0, status="completed", latency_seconds=.8),
            dict(schedule_index=1, status="busy", latency_seconds=2.),
            dict(schedule_index=2, status="failed", latency_seconds=.5),
        ])

    def test_rotates_inputs_independently_on_fixed_schedule(self):
        # Serialize only the mock workers so their call order is deterministic.
        with patch.object(load_probe, "ThreadPoolExecutor", return_value=ThreadPoolExecutor(1)), \
                patch.object(load_probe, "sleep") as sleep, patch.object(load_probe, "monotonic", return_value=10), \
                patch.object(load_probe, "attempt", return_value=("busy", .01)) as attempt:
            load_probe.measure(8765, "0,1", "101,102,103", 7, 2)
        self.assertEqual([c.args for c in attempt.call_args_list], [
            (8765, "0", "101", 10), (8765, "1", "102", 10.5), (8765, "0", "103", 11),
            (8765, "1", "101", 11.5), (8765, "0", "102", 12), (8765, "1", "103", 12.5),
            (8765, "0", "101", 13),
        ])
        self.assertEqual(sleep.call_args_list, [call(i/2) for i in range(7)])

    def test_cost_includes_rejects_and_budget_misses_without_returning_identifiers(self):
        def post(port, path):
            self.assertEqual(port, 8765)
            pid = path.split("ids=")[1].split("&")[0]
            if pid == "90004":
                return 503, {"detail": "private"}
            row = dict(pid=pid, passed=pid != "90002", images=["private"])
            cost = {"90001": 5, "90002": 3, "90003": 21, "90005": 6}[pid]
            return 200, dict(results=[row], session="private", total_paise=cost)

        with patch.object(load_probe, "_post", side_effect=post) as send, patch.object(load_probe, "sleep"), \
                patch.object(load_probe, "_verify"), patch.object(load_probe, "_pictures", return_value=True):
            summary = load_probe.measure(8765, "70001,70002", "90001,90002,90003,90004,90005", 5, 4)
        self.assertEqual(send.call_count, 5)
        send.assert_any_call(8765, "/api/try?ids=90003&sample=70001")
        self.assertEqual([r["status"] for r in summary["rows"]], ["completed","rejected","budget","busy","completed"])
        self.assertEqual(summary["compute_paise"], 35)
        self.assertEqual(summary["compute_paise_per_delivered_set"], 17.5)
        self.assertEqual(summary["unpriced_requests"], 0)
        self.assertFalse(any(s in json.dumps(summary) for s in ("private", "90003", "70001")))

    def test_unpriced_work_and_no_deliveries_do_not_claim_free_compute(self):
        row = dict(pid="101", passed=True, images=[])
        good = (200, dict(results=[row], total_paise=5))
        with patch.object(load_probe, "sleep"), patch.object(load_probe, "_verify"), \
                patch.object(load_probe, "_pictures", return_value=True):
            for failure in [OSError(), (500, {}), (200, dict(results=[row])),
                            (200, dict(results=[row], total_paise=float("nan")))]:
                with self.subTest(failure=failure), patch.object(load_probe, "_post", side_effect=[good, failure]):
                    report = load_probe.measure(8765, "0", "101", 2, 1)
                    self.assertEqual(report["unpriced_requests"], 1)
                    self.assertIsNone(report["compute_paise_per_delivered_set"])
                    self.assertIsNone(report["compute_paise"])
                    json.dumps(report, allow_nan=False)
            with patch.object(load_probe, "_post", return_value=(503, {})):
                report = load_probe.measure(8765, "0", "101", 1, 1)
                self.assertIsNone(report["compute_paise_per_delivered_set"])
                self.assertEqual(report["compute_paise"], 0)
                # The original single-attempt API still unpacks as two values.
                status, _ = load_probe.attempt(8765, "0", "101", 0)
                self.assertEqual(status, "busy")

    def test_only_bounded_demo_sample_traffic(self):
        for sample, n, rate in [("photo",1,1),("0",41,2),("2",3,float("nan"))]:
            with self.assertRaises(ValueError):
                load_probe.measure(8765,sample,"123",n,rate)
        for sample, pid in [("0,", "1"), ("1,,2", "1"), ("0", "1,a"), ("0", "1,٢"), ("1,2", "")]:
            with self.assertRaises(ValueError):
                load_probe.measure(8765, sample, pid, 1, 1)
