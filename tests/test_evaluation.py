import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "tryon" / "evaluation.py"
SPEC = importlib.util.spec_from_file_location("tryon_evaluation", MODULE)
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)
evaluate = evaluation.evaluate
COMPARE_SPEC = importlib.util.spec_from_file_location("compare", MODULE.parents[1] / "eval" / "compare.py")
comparison = importlib.util.module_from_spec(COMPARE_SPEC)
COMPARE_SPEC.loader.exec_module(comparison)


def triple(widths=(200, 190, 210), offsets=(-1, -5, 3)):
    views = [
        dict(yaw=0, ear_contact="none"),
        dict(yaw=-16, ear_contact="ear", ear_gap_px=1.25),
        dict(yaw=17, ear_contact="hair", ear_gap_px=0),
    ]
    for view, width, offset in zip(views, widths, offsets):
        view.update(normalized_width_px=width, bridge_offset_px=offset)
    return dict(passed=True, seconds=1, paise=5, views=views)


class FakeEngine:
    def __init__(self):
        self.frames = {str(i): object() for i in range(5)}
        self.calls = []

    def run(self, image, pids, dim=False):
        self.calls.append((image, pids, dim))
        return {"results": [{"pid": pids[0], "passed": len(self.calls) != 2,
                              "reason": "ok" if len(self.calls) != 2 else "quality",
                              "seconds": 20, "paise": 21, "views": []}],
                "trace": [], "face": {}}


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.faces = self.root / "faces"
        self.faces.mkdir()
        for i in range(5):
            (self.faces / f"face{i}.jpg").write_bytes(b"fake")
        self.output = self.root / "out"

    def tearDown(self):
        self.temp.cleanup()

    def test_sampling_and_gates_include_failed_rows(self):
        engine = FakeEngine()
        result = evaluate(engine, self.faces, self.output, count=4)
        self.assertEqual([c[2] for c in engine.calls], [False, True, False, True])
        self.assertEqual(result["cost_paise"]["max"], 21)
        self.assertEqual(result["latency_seconds"]["within_20_seconds"], 4)
        self.assertFalse(result["latency_seconds"]["time_gate"])
        self.assertEqual(result["quality"]["accepted_triples"], 0)
        self.assertIsNone(result["quality"]["median_scale_drift_pct"])
        self.assertNotIn(".jpg", json.dumps(result))
        records = [json.loads(x) for x in (self.output / "pairs.jsonl").read_text().splitlines()]
        self.assertEqual(len(set(r["face"] for r in records)), 4)

    def test_replay_preserves_dim_and_manifest_relative_paths(self):
        manifest_dir = self.root / "manifests"
        manifest_dir.mkdir()
        face = self.faces / "face0.jpg"
        manifest = manifest_dir / "replay.jsonl"
        manifest.write_text(json.dumps({"face": "../faces/face0.jpg", "pid": "0", "dim": True}) + "\n")
        engine = FakeEngine()
        evaluate(engine, self.faces, self.output, replay=manifest)
        self.assertTrue(engine.calls[0][2])

    def test_baseline_is_never_overwritten_by_its_own_replay(self):
        evaluate(FakeEngine(), self.faces, self.output, count=3)
        manifest = self.output/"pairs.jsonl"
        original = manifest.read_bytes()
        with self.assertRaisesRegex(ValueError,"different output directory"):
            evaluate(FakeEngine(), self.faces, self.output, replay=manifest)
        self.assertEqual(manifest.read_bytes(),original)

    def test_unmeasured_case_cannot_be_counted_as_free(self):
        manifest = self.root/"incomplete.jsonl"
        manifest.write_text(json.dumps(dict(face="private.jpg",pid="1",dim=False,
                                            result={"results":[]})))
        with self.assertRaisesRegex(ValueError,"one measured result on line 1"):
            comparison.read(manifest)

    def test_count_validation(self):
        with self.assertRaises(ValueError):
            evaluate(FakeEngine(), self.faces, self.output, count=6)

    def test_quality_uses_three_view_spread_and_measured_contacts(self):
        rows = [triple(), triple((100, 100, 100)), triple((200, 201, 209))]
        summary = evaluation.quality_summary(rows)
        self.assertEqual(summary["median_scale_drift_pct"], 4.5)
        self.assertEqual(summary["median_abs_bridge_offset_px"], 3)
        self.assertEqual(summary["weak_turns"], 3)  # 17 degrees is not weak.
        self.assertEqual(summary["mean_abs_turn_error_deg"], 7.5)
        right, left = summary["by_view"]["right"], summary["by_view"]["left"]
        self.assertEqual(right["ear_contact"], {"ear": 3})
        self.assertEqual(right["median_ear_gap_px"], 1.25)
        self.assertEqual(left["ear_contact"], {"hair": 3})
        self.assertEqual(left["measured_gaps"], 0)
        self.assertIsNone(left["max_ear_gap_px"])

    def test_replay_matches_each_optional_observation_by_key_and_view(self):
        before = {"private.jpg": triple(), "old.jpg": triple(), "lost.jpg": triple()}
        after = {"lost.jpg": dict(triple(), passed=False), "old.jpg": triple(),
                 "private.jpg": triple((200, 201, 200), (None, -2, 0))}
        before["old.jpg"]["views"] = [{"yaw": 0}, {"yaw": -24}, {"yaw": 24}]
        after["private.jpg"]["views"][1].update(ear_contact="estimated", ear_gap_px=None)
        report = comparison.compare(before, after)
        self.assertNotIn(".jpg", json.dumps(report))
        self.assertEqual(report["regressed"], 1)
        old, new = report["paired_quality"]["before"], report["paired_quality"]["after"]
        for summary in (old, new):
            self.assertEqual(summary["accepted_triples"], 2)
            self.assertEqual(summary["turns"], 4)
            self.assertEqual(summary["scale_sets"], 1)
            self.assertEqual(summary["bridge_views"], 2)
            self.assertEqual(summary["by_view"]["right"]["measured_gaps"], 0)
        self.assertEqual(old["median_scale_drift_pct"], 10)
        self.assertEqual(new["median_scale_drift_pct"], .5)
        self.assertEqual(old["median_abs_bridge_offset_px"], 4)
        self.assertEqual(new["median_abs_bridge_offset_px"], 1)
        self.assertEqual(new["by_view"]["right"]["ear_contact"], {"estimated": 1})

    def test_malformed_or_partial_widths_are_not_zero_drift(self):
        summary = evaluation.quality_summary([triple((0, 100, 100)), triple((100, None, 100)),
                                              triple((100, float("nan"), 100))])
        self.assertEqual(summary["scale_sets"], 0)
        self.assertIsNone(summary["median_scale_drift_pct"])
        self.assertEqual(summary["bridge_views"], 9)


if __name__ == "__main__":
    unittest.main()
