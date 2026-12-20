import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from eval.contrast_audit import audit, main
from tests.test_release_gate import case, write


def set_rim(record, view, value):
    record["result"]["results"][0]["views"][view]["rim_visible"] = value


class ContrastAuditTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.groups = []
        for start in (0, 40, 80):
            paths = [root / f"{start}-{name}.jsonl" for name in ("old", "prior", "new")]
            self.groups.append(paths)
            rows = [case(start+i) for i in range(40)]
            set_rim(rows[0], 1, .96)
            write(paths[0], rows)
            set_rim(rows[0], 1, .91)
            set_rim(rows[1], 2, .94)
            write(paths[1], reversed(rows))
            set_rim(rows[0], 1, .96)
            set_rim(rows[1], 2, 1)
            write(paths[2], rows)
        self.original, self.previous, self.candidate = self.groups[0]
        self.rows = [json.loads(line) for line in self.candidate.read_text().splitlines()]

    def cli(self, code):
        args = [arg for group in self.groups for arg in ("--group", *map(str, group))]
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main(args), code)
        self.assertNotIn("private", stream.getvalue())
        return json.loads(stream.getvalue())

    def test_recovers_only_same_views_in_any_order(self):
        report = self.cli(0)
        self.assertEqual(report["totals"]["recovered_to_original"], 6)
        for group in report["groups"]:
            self.assertEqual(group["historical_paired_views"], 120)
            self.assertEqual(group["old_drops"], 2)
            self.assertEqual(group["retained_old_drop_views"], 2)
            self.assertEqual(group["new_declines_vs_previous"], 0)

    def test_partial_recovery_passes_previous_only(self):
        set_rim(self.rows[0], 1, .95)
        write(self.candidate, self.rows)
        group = self.cli(1)["groups"][0]
        self.assertTrue(group["gates"]["previous"]["passed"])
        self.assertFalse(group["gates"]["original"]["passed"])
        self.assertEqual(group["recovered_to_original"], 1)
        self.assertEqual(group["still_below_original"], 1)

    def test_extra_previous_success_also_protected(self):
        self.rows[3] = case(3, False)
        write(self.original, self.rows)
        self.rows[3] = case(3)
        set_rim(self.rows[3], 0, .99)
        write(self.candidate, self.rows)
        group = self.cli(1)["groups"][0]
        self.assertTrue(group["gates"]["original"]["passed"])
        self.assertFalse(group["gates"]["previous"]["passed"])
        self.assertEqual(group["new_declines_vs_previous"], 1)

    def test_missing_views_and_unrelated_product_regression_fail(self):
        self.rows[0] = case(0, False)
        self.rows[2]["result"]["results"][0]["temple_texture"] = False
        write(self.candidate, self.rows)
        group = self.cli(1)["groups"][0]
        self.assertEqual(group["missing_old_drop_views"], 1)
        self.assertEqual(group["retained_old_drop_views"], 1)
        self.assertEqual(group["gates"]["original"]["lost_lines"], [1])
        self.assertTrue(group["gates"]["previous"]["product_declines"])

    def test_rejects_invalid_and_mismatched_comparisons(self):
        for groups in ([], self.groups[:2], self.groups[:1]*3):
            self.assertFalse(audit(groups)["passed"])
        self.rows[0]["face"] = "private-mismatch"
        write(self.previous, self.rows)
        self.assertIn("error", self.cli(1))
        self.candidate.write_text("not-json")
        self.assertIn("error", self.cli(1))
