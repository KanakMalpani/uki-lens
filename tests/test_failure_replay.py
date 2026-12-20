import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tryon.evaluation import evaluate


class FailureReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prior = self.root / "before"
        self.prior.mkdir()
        self.output = self.root / "after"
        self.faces = self.root / "faces"
        self.faces.mkdir()
        self.frames = {"1": None, "2": None, "3": None}
        for pid in self.frames:
            (self.faces / f"{pid}.jpg").write_bytes(pid.encode())
        self.calls = []

    def run_pair(self, image, ids, dim):
        self.calls.append((image, ids, dim))
        return {"results": [dict(pid=ids[0], passed=ids[0] != "3", seconds=1, paise=5)]}

    def replay(self, *rows):
        manifest = self.prior / "pairs.jsonl"
        manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        engine = SimpleNamespace(frames=self.frames, run=self.run_pair)
        return evaluate(engine, self.faces, self.output, replay_failures=self.prior)

    @staticmethod
    def pair(pid, passed=False, dim=False):
        return dict(face=f"{pid}.jpg", pid=pid, dim=dim,
                    result=dict(results=[dict(pid=pid, passed=passed)]))

    def test_selects_original_failures_including_missing_result(self):
        (self.prior / "failures.jsonl").write_text("stale")
        missing = self.pair("3")
        missing["result"]["results"] = []
        summary = self.replay(self.pair("1", passed=True), self.pair("2", dim=True), missing)
        self.assertEqual(self.calls, [(b"2", ["2"], True), (b"3", ["3"], False)])
        self.assertEqual(summary["recovery"], dict(previously_failed=2, recovered=1, still_failed=1))
        self.assertEqual(summary["status"], "failed")
        self.assertIsNone(summary["quality_gate"]["met"])
        self.assertIsNone(summary["latency_seconds"]["time_gate"])
        self.assertEqual(json.loads((self.output / "summary.json").read_text()), summary)
        self.assertEqual(json.loads((self.output / "failures.jsonl").read_text())["pid"], "3")
        self.assertNotIn(".jpg", json.dumps(summary))

    def test_no_failures_is_an_empty_diagnostic(self):
        summary = self.replay(self.pair("1", passed=True))
        self.assertEqual(self.calls, [])
        self.assertEqual(summary["status"], "no_failures")
        self.assertEqual(summary["requested"], 0)
        self.assertEqual((self.output / "pairs.jsonl").read_text(), "")

    def test_complete_recovery(self):
        summary = self.replay(self.pair("1"))
        self.assertEqual(summary["status"], "passed")
        self.assertEqual(summary["recovery"]["recovered"], 1)

    def test_over_budget_recovery_fails_status(self):
        for seconds, paise in [(20.01, 20), (20, 20.01)]:
            with self.subTest(seconds=seconds, paise=paise):
                self.run_pair = lambda *args, **kwargs: {
                    "results": [dict(pid="1", passed=True, seconds=seconds, paise=paise)]}
                summary = self.replay(self.pair("1"))
                self.assertEqual(summary["status"], "failed")

    def test_rejects_invalid_and_duplicate_pairs_before_inference(self):
        (self.root / "outside.jpg").write_bytes(b"outside")
        pair = self.pair("1")
        for rows in ([dict(pair, face="../outside.jpg")], [dict(pair, pid="4", result=dict(results=[]))],
                     [dict(pair, dim=None)], [dict(pair, pid="2")], [pair, pair]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.replay(*rows)
        self.assertEqual(self.calls, [])

    def test_preserves_prior_evaluation(self):
        self.output = self.prior
        with self.assertRaisesRegex(ValueError, "different output"):
            self.replay(self.pair("1"))
        self.assertEqual(self.calls, [])
