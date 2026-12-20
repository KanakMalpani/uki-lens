import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from eval.economy_audit import audit, batch_audit, main
from tests.test_release_gate import case, write


def request(index, *prices, rejected=(), queue=0):
    """Synthetic rate of five paise per busy second."""
    record = case(index)
    run = record["result"]
    total = sum(prices)
    run.update(hardware="simulated", profile="economy", projected_usd_per_hour=1.8, inr_per_usd=100,
               total_seconds=total / 5, total_paise=total, queue_seconds=queue, results=[],
               face={}, trace=[dict(stage="Input and face checks")])
    for offset, price in enumerate(prices):
        row = case(index + offset, offset not in rejected)["result"]["results"][0]
        row.update(seconds=total / 5 + queue, paise=price)
        run["results"].append(row)
        if row["passed"]:
            row.update(single_frame_paise=price + 2)
            run["trace"].append(dict(pid=row["pid"], stage="Encode three views", seconds=.04))
    return record


class EconomyAuditTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def log(self, *records):
        path = self.root / f"private-{len(list(self.root.iterdir()))}.jsonl"
        write(path, records)
        return path

    def cli(self, code, *args):
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main(list(map(str, args))), code)
        self.assertNotIn("private", stream.getvalue())
        return json.loads(stream.getvalue())

    def test_failures_queue_and_strict_targets(self):
        baseline = self.log(request(1, 6), request(2, 7), request(3, .5, rejected=(0,)))
        after = self.log(request(3, .6, rejected=(0,)), request(2, 4.2), request(1, 3.6, queue=2))
        result = self.cli(1, "--pair", baseline, after)
        self.assertFalse(result["quality_preserved"])  # Partial run
        marginal = result["before"]["marginal"]
        self.assertEqual(marginal["paise_per_delivery"], 6.75)
        self.assertEqual(marginal["under_6p"]["accepted_sets"], 0)
        self.assertEqual(marginal["under_7p"]["accepted_sets"], 1)
        loaded = result["after"]["loaded"]
        self.assertEqual(loaded["paise_per_delivery"], 7)
        self.assertEqual(loaded["under_6p"]["accepted_sets"], 0)
        self.assertEqual(loaded["under_7p"], dict(accepted_sets=1, mean_including_failures=False))
        self.assertEqual(loaded["accepted_paise"], dict(p50=6.5, p95=6.95, maximum=7))
        self.assertEqual(result["after"]["completed_seconds"]["maximum"], 2.72)

    def test_full_release_and_matched_quality(self):
        pairs = []
        for start in (0, 40, 80):
            rows = [request(i, 3.5) for i in range(start, start+40)]
            pairs.append((self.log(*rows), self.log(*reversed(rows))))
        args = [arg for pair in pairs for arg in ("--pair", *pair)]
        result = self.cli(0, *args)
        self.assertTrue(result["passed"])
        self.assertEqual(result["matched_completions"], 120)

        # A perfect release gate alone cannot establish a cheaper serving cost.
        for group, (_, path) in enumerate(pairs):
            start = 40 * group
            write(path, [request(i, 4.2) for i in range(start, start+40)])
        result = self.cli(1, *args)
        self.assertTrue(result["quality_preserved"])
        self.assertFalse(result["passed"])

        # A drop above the existing threshold is reported separately.
        rows[0]["result"]["results"][0]["views"][1]["final_cosine"] = .61
        write(pairs[-1][0], rows)
        result = audit(pairs)
        self.assertTrue(result["release_gate"]["passed"])
        self.assertEqual(result["identity_declines"], 1)
        self.assertFalse(result["quality_preserved"])
        rows[1]["result"]["results"][0]["views"][2]["rim_visible"] = .99
        rows[2] = request(82, 2, rejected=(0,))
        write(pairs[-1][1], rows)
        result = audit(pairs)
        self.assertFalse(result["release_gate"]["passed"])
        self.assertEqual(result["lost"], 1)
        self.assertEqual(result["by_view"]["left"]["rim_visible"]["degraded"], 1)

    def test_fail_closed_mismatch_corrupt_price_or_missing_evidence(self):
        path = self.log(request(0, 4))
        self.cli(2, "--pair", path, self.log(request(1, 4)))
        self.cli(2, "--pair", path, self.root / "private-missing")
        self.cli(2, "--pair", path, path, "--pair", path, path)
        for field, bad in (("total_paise", 3), ("hardware", "other")):
            record = request(0, 4)
            record["result"][field] = bad
            self.cli(2, "--pair", path, self.log(record))
        record = request(0, 4)
        del record["result"]["results"][0]["views"][2]["final_cosine"]
        self.cli(2, "--pair", path, self.log(record))

    def test_legacy_baseline_only_and_strict_per_group_queue_inclusive_deadline(self):
        pairs = []
        for start in (0, 40, 80):
            rows = [request(i, 3) for i in range(start, start+40)]
            candidate = self.log(*rows)
            for row in rows:
                del row["result"]["profile"]
            pairs.append((self.log(*rows), candidate))
        self.assertTrue(audit(pairs)["passed"])
        baseline, candidate = pairs[-1]
        self.cli(2, "--pair", baseline, baseline)
        self.cli(2, "--pair", baseline, self.log(request(80, 3)))
        rows = [request(i, 3) for i in range(80, 120)]
        rows[0]["result"]["profile"] = "standard"
        write(candidate, rows)
        with self.assertRaisesRegex(ValueError, "economy candidate"):
            audit(pairs)
        for i in range(3):
            rows[i] = request(80+i, 3, queue=19.4)
        write(candidate, rows)
        report = audit(pairs)
        self.assertTrue(report["release_gate"]["passed"])
        self.assertEqual(report["complete_under_20s_by_group"][-1]["after"], 37)
        self.assertFalse(report["timely_groups"])
        self.assertFalse(report["passed"])
        rows[2] = request(82, 3, queue=19.39999)
        write(candidate, rows)
        self.assertTrue(audit(pairs)["passed"])

    def test_batch_charges_whole_request_once_including_retakes_and_partial_sets(self):
        full = request(0, 3, 3, 3, queue=1)
        partial = request(3, 1, 2, 3, rejected=(0,))
        retake = request(6, .5, .5, .5, rejected=(0, 1, 2))
        report = self.cli(0, "--batch", self.log(full, partial), self.log(retake))
        self.assertEqual(report["requests"], 3)
        self.assertEqual(report["fully_delivered_requests"], 1)
        self.assertEqual(report["primary_delivered"], 1)
        self.assertEqual(report["attempted_sets"], 9)
        self.assertEqual(report["delivered_sets"], 5)
        self.assertEqual(report["marginal"]["paise_per_delivery"], 3.3)
        self.assertEqual(report["loaded"]["paise_per_delivery"], 5.5)
        self.assertEqual(report["loaded"]["under_6p"]["accepted_sets"], 5)
        self.assertEqual(report["request_seconds"]["maximum"], 2.8)
        self.assertEqual(report["accepted_frame_only_paise"]["p50"], .2)
        self.assertEqual(report["estimated_standalone_paise"]["p50"], 5)
        failed = batch_audit([self.log(retake)])
        self.assertIsNone(failed["loaded"]["paise_per_delivery"])
        self.assertIsNone(failed["loaded"]["accepted_paise"])
        self.assertFalse(failed["loaded"]["under_7p"]["mean_including_failures"])

    def test_batch_validates_all_products_trace_and_request(self):
        path = self.log(request(0, 1, 2, 3))
        self.cli(2, "--batch", path, path)
        self.cli(2, "--batch", self.log(request(0, 1)))
        self.cli(2, "--pair", path, path)
        for index in range(3):
            record = request(0, 1, 2, 3)
            row = record["result"]["results"][index]
            row["views"][2]["pupils_inside"] = False
            self.cli(2, "--batch", self.log(record))
        for mutate in (
            lambda r: r.update(pid="private"),
            lambda r: r["result"]["trace"].pop(),
            lambda r: r["result"]["trace"][1].update(seconds=10),
            lambda r: r["result"]["results"][2].update(pid="0"),
            lambda r: r["result"]["results"][1].update(single_frame_paise=.5),
            lambda r: r["result"].update(total_paise=4),
            lambda r: r["result"].update(mode="three"),
            lambda r: r["result"].pop("profile"),
            lambda r: r["result"].update(profile="standard"),
            lambda r: r["result"].update(queue_seconds=18.8),  # 20s including queue
        ):
            record = request(0, 1, 2, 3)
            mutate(record)
            self.cli(2, "--batch", self.log(record))


if __name__ == "__main__":
    unittest.main()
