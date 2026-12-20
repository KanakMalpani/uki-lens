import json
import tempfile
import unittest
from pathlib import Path

from eval.capacity import capacity


def record(passed, seconds, paise):
    row = dict(passed=passed, views=[{}, {}, {}] if passed else [], seconds=seconds + 30)
    return dict(face="private.png", result=dict(results=[row], total_seconds=seconds,
                                                total_paise=paise, queue_seconds=30))


class CapacityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def manifest(self, *records, name="pairs.jsonl"):
        path = self.root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        return path

    def test_pool_failed_work_without_queue_or_identifiers(self):
        first = self.manifest(record(True, 2, 10), record(False, 1, 5))
        second = self.manifest(record(True, 3, 15), name="second.jsonl")
        report = capacity([first, second], 21600, .5)
        self.assertEqual((report["total"], report["accepted"]), (3, 2))
        self.assertEqual(report["busy_seconds_per_accepted"], 3)
        self.assertEqual(report["busy_paise_per_accepted"], 15)
        self.assertEqual(report["projected_paise_per_accepted"], 30)
        self.assertEqual(report["equivalent_workers"], 1.5)
        self.assertEqual(report["whole_workers"], 2)
        self.assertEqual(report["projected_compute_inr_per_day"], 6480)
        self.assertEqual(report["whole_fleet_inr_per_day"], 8640)
        self.assertNotIn("private", json.dumps(report))

    def test_no_accepted_sets_has_no_projection(self):
        empty_result = record(False, 1, 3)
        empty_result["result"]["results"] = []
        report = capacity([self.manifest(empty_result, record(False, 1, 3))], 1)
        self.assertEqual((report["total"], report["accepted"]), (2, 0))
        self.assertEqual(report["utilization"], .6)
        self.assertIsNone(report["busy_seconds_per_accepted"])
        self.assertIsNone(report["projected_compute_inr_per_day"])
        self.assertIsNone(report["whole_workers"])

    def test_invalid_input(self):
        for target, utilization in [(0, .6), (1.5, .6), (2, 0), (1, 1.1), (2, float("nan"))]:
            with self.assertRaises(ValueError):
                capacity([self.manifest(record(True, 1, 2))], target, utilization)
        for paths in [[], [self.manifest()]]:
            with self.assertRaises(ValueError):
                capacity(paths, 1)
        partial = record(True, 1, 3)
        partial["result"]["results"][0]["views"].pop()
        for bad in [partial, {}, record(False, -1, 3), record(True, 1, float("inf")),
                    record(True, True, 4), record("yes", 1, 4)]:
            with self.assertRaisesRegex(ValueError, "manifest 1, line 2"):
                capacity([self.manifest(record(True, 1, 3), bad)], 1)
        path = self.manifest()
        path.write_text("private.png", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest 1, line 1"):
            capacity([path], 1)
