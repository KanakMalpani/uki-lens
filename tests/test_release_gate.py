import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from eval.release_gate import main, release_gate


def case(index, passed=True):
    pid = str(index)
    views = [dict(yaw=yaw, portrait_cosine=.48, final_cosine=.363, pupils_inside=True,
                  outside_changes=0, width_ratio=.88, normalized_width_px=210,
                  bridge_offset_px=0, rim_color_match=1, rim_connected=1, rim_visible=1,
                  tinted=False, hinge_overlap_px=1, arm_px=12, ear_contact=contact,
                  ear_gap_px=3 if contact == "ear" else None)
             for yaw, contact in [(9, "none"), (-10, "ear"), (40, "hair")]]
    row = dict(pid=pid, passed=passed, reason="" if passed else "private rejection",
               fit=dict(ratio=1, width_mm=138, source="catalog"), temple_texture=True,
               views=views if passed else [], seconds=20, paise=20)
    return dict(face=f"private-{index}.jpg", pid=pid, dim=bool(index % 2),
                result=dict(mode="single", results=[row], total_seconds=20, total_paise=20))


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class ReleaseGateTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.pairs = []
        for group in range(3):
            folder = root / str(group)
            folder.mkdir()
            after = folder / "candidate.jsonl"
            self.pairs.append((folder, after))
            start = group * 40
            write(folder / "pairs.jsonl", [case(start + i, i < 37) for i in range(40)])
            write(after, [case(start + i, i < 38) for i in reversed(range(40))])
        self.after = self.pairs[0][1]
        self.rows = [json.loads(line) for line in self.after.read_text().splitlines()]

    def check_failure(self, problem, rows=None):
        write(self.after, self.rows if rows is None else rows)
        report = release_gate(self.pairs)
        self.assertFalse(report["passed"])
        self.assertNotIn("private", json.dumps(report))
        self.assertIn(problem, json.dumps(report["groups"][0]))

    def test_cli_order_independent_and_inclusive_limits(self):
        args = [s for before, after in self.pairs for s in ("--pair", str(before), str(after))]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(args), 0)
        report = json.loads(output.getvalue())
        self.assertTrue(report["passed"])
        self.assertNotIn("private", output.getvalue())
        for group in report["groups"]:
            self.assertEqual((group["previous"], group["completed"], group["recovered"]), (37, 38, 1))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(args[:-3]), 1)

    def test_exact_groups_and_no_overlap(self):
        self.assertFalse(release_gate(self.pairs * 2)["passed"])
        report = release_gate([self.pairs[0]] * 3)
        self.assertFalse(report["passed"])
        self.assertIn("overlap", report["groups"][1]["error"])
        self.check_failure("40 distinct", self.rows[:-1])
        self.check_failure("duplicate", self.rows + [self.rows[0]])
        self.check_failure("keys differ", self.rows[:-1] + [case(400)])
        self.rows[0]["dim"], self.rows[1]["dim"] = False, True
        self.check_failure("keys differ")
        self.rows[0]["dim"] = 0
        self.check_failure("invalid case key")

    def test_total_cannot_compensate_for_weak_group_or_lost_pass(self):
        for group in (1, 2):
            write(self.pairs[group][1], [case(40 * group + i) for i in range(40)])
        self.rows[2] = case(37, False)
        self.check_failure('"completed": 37')
        self.rows[:3] = [case(39), case(38), case(37)]
        self.rows[3] = case(36, False)
        self.check_failure('"lost_lines": [4]')

    def test_missing_or_mismatched_results_and_untrusted_errors(self):
        self.rows[0]["result"]["results"] = []
        self.check_failure("single-selfie")
        self.rows[0] = case(39)
        self.rows[0]["result"]["results"][0]["pid"] = "private"
        self.check_failure("PID")
        self.rows[0]["result"]["mode"] = "three"
        self.check_failure("single-selfie")
        self.after.write_text("private.jpg", encoding="utf-8")
        report = release_gate(self.pairs)
        self.assertFalse(report["passed"])
        self.assertNotIn("private", json.dumps(report))

    def test_baseline_also_requires_evidence_and_paths_stay_private(self):
        folder = self.pairs[0][0]
        rows = [case(i) for i in range(40)]
        del rows[0]["result"]["results"][0]["views"][0]["portrait_cosine"]
        write(folder / "pairs.jsonl", rows)
        report = release_gate(self.pairs)
        self.assertFalse(report["passed"])
        problem = report["groups"][0]["error"]
        self.assertIn("before line 1", problem)
        self.assertIn("front.portrait_cosine", problem)
        self.pairs[0] = (folder / "private.jpg", self.after)
        report = release_gate(self.pairs)
        self.assertFalse(report["passed"])
        self.assertNotIn("private", json.dumps(report))

    def test_all_attempts_require_measured_time_and_cost(self):
        for i in (0, 2, 3):  # retained rejection, new acceptance, retained acceptance
            for metric, bad in (("seconds", 20.01), ("paise", None), ("seconds", True),
                                ("paise", float("nan")), ("seconds", -1), ("paise", 0),
                                ("total_seconds", float("inf")), ("total_paise", 21)):
                with self.subTest(line=i + 1, metric=metric, bad=bad):
                    self.rows[i] = case(39 - i, i != 0)
                    run = self.rows[i]["result"]
                    (run if metric.startswith("total") else run["results"][0])[metric] = bad
                    self.check_failure(metric)
            self.rows[i] = case(39 - i, i != 0)

    def test_new_acceptance_needs_verified_pose_identity_optics_and_fit(self):
        for metric, bad in (("yaw", 24), ("portrait_cosine", .479), ("final_cosine", .362),
                            ("pupils_inside", 1), ("outside_changes", False), ("width_ratio", .879),
                            ("rim_color_match", .969), ("rim_visible", .59), ("rim_connected", .849),
                            ("hinge_overlap_px", 0), ("arm_px", 11), ("ear_contact", None),
                            ("ear_gap_px", None), ("ear_gap_px", 3.1), ("ear_gap_px", -1),
                            ("normalized_width_px", 0), ("bridge_offset_px", float("nan"))):
            with self.subTest(metric=metric, bad=bad):
                self.rows[2] = case(37)
                self.rows[2]["result"]["results"][0]["views"][1][metric] = bad
                self.check_failure("right." + metric)
        self.rows[2]["result"]["results"][0]["views"].pop()
        self.check_failure("three views")

    def test_product_degradation_even_above_absolute_limits(self):
        row = self.rows[3]["result"]["results"][0]
        row["temple_texture"] = False
        row["fit"]["width_mm"] += 1
        for view in row["views"]:
            view["tinted"] = True
        row["views"][2].update(rim_visible=.99, rim_connected=.99, rim_color_match=.99,
                               ear_contact="estimated")
        write(self.after, self.rows)
        report = release_gate(self.pairs)
        self.assertFalse(report["passed"])
        declines = report["groups"][0]["product_declines"]
        for issue in ("temple_texture", "catalogue width", "front.tinted", "left.ear_contact",
                      "left.rim_visible", "left.rim_connected", "left.rim_color_match"):
            self.assertTrue(any(message.startswith("line 4 " + issue) for message in declines))


if __name__ == "__main__":
    unittest.main()
