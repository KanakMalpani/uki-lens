import json
import tempfile
import unittest
from pathlib import Path

from eval.p5_audit import audit


def case(name, duration, passed=True, queue=0):
    stages = ["Input and face checks"]
    if passed:
        stages += ["Retry weak turn from verified front", "Encode three views"]
    row = dict(pid="42", passed=passed, views=[{}, {}, {}] if passed else [],
               reason="" if passed else "retake", seconds=0, paise=0)
    run = dict(mode="single", hardware="simulated", projected_usd_per_hour=2, inr_per_usd=90,
               queue_seconds=queue, total_seconds=duration, total_paise=duration * 5, face={},
               results=[row], trace=[dict(stage=s) for s in stages])
    return dict(face=name, pid="42", dim=False, result=run)


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def log(self, *rows):
        path = self.root / f"log{len(list(self.root.iterdir()))}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return path

    def test_queue_counts_for_latency_only_and_failed_work_costs_money(self):
        before = self.log(case("private", 1, queue=19), case("other", .5, False))
        after = self.log(case("other", 2.1), case("private", 1.5))
        report = audit([(before, after)], .5, [(2, 3)])
        self.assertNotIn("private", json.dumps(report))
        self.assertEqual(report["complete_under_20s_by_group"], [dict(attempts=2, before=0, after=2)])
        self.assertEqual(report["before"]["loaded_paise_per_completion"], 15)
        self.assertEqual(report["before"]["loaded_paise_per_completion_with_replay_startup"], 35)
        self.assertEqual(report["after"]["loaded_over_20p"], 1)
        self.assertEqual(report["after"]["marginal_over_20p"], 0)
        self.assertEqual(report["after"]["turn_retries"], 2)
        self.assertEqual(report["after"]["completed_seconds"]["p95"], 2.07)
        self.assertEqual(report["after"]["matched_seconds"]["p95"], 1.5)
        self.assertEqual(report["paired_delta_seconds"]["p50"], -18.5)
        self.assertEqual((report["regained"], report["lost"]), (1, 0))

    def test_post_encode_product_history_is_billed_and_never_replaces_encoding(self):
        checked = case("a", 1.1)
        checked["result"]["trace"].append({"stage":"Product regression check"})
        before = self.log(case("a",1))
        self.assertEqual(audit([(before,self.log(checked))])["paired_delta_seconds"]["p50"],.1)
        del checked["result"]["trace"][-2]
        with self.assertRaises(ValueError):
            audit([(before,self.log(checked))])

    def test_economics_require_explicit_scenario_inputs(self):
        path = self.log(case("a", 1))
        pairs = [(path, path)]
        base = audit(pairs, .5)["after"]
        economics = base["economics_100m"]
        self.assertIsNone(base["startup_seconds"])
        self.assertEqual(economics["busy_compute_floor_inr"], 5_000_000)
        self.assertEqual(economics["loaded_compute_inr"], 10_000_000)
        self.assertEqual(economics["break_even_incremental_contribution_inr_per_set"], .1)
        self.assertNotIn("contribution_less_compute_inr", economics)
        scenario = audit(pairs, .5, cart_lift_pp=.5, conversion=.25, contribution=100)
        estimate = scenario["after"]["economics_100m"]
        self.assertEqual(estimate["break_even_extra_orders"], 100_000)
        self.assertEqual(estimate["break_even_cart_lift_pp"], .4)
        self.assertEqual(estimate["incremental_orders"], 125_000)
        self.assertEqual(estimate["contribution_less_compute_inr"], 2_500_000)

    def test_no_success_has_no_economics_or_paired_tail(self):
        pair = self.log(case("a", 1)), self.log(case("a", 1, False))
        report = audit([pair])
        self.assertEqual(report["lost"], 1)
        self.assertIsNone(report["paired_delta_seconds"])
        self.assertIsNone(report["after"]["economics_100m"])

    def test_fail_closed_on_mismatched_cases_or_corrupt_measurements(self):
        a = self.log(case("a", 1))
        for other in (self.log(), self.log(case("b", 1)), self.log(case("a", 1), case("a", 1))):
            with self.assertRaises(ValueError):
                audit([(a, other)])
        for field, value in (("hardware", "different"), ("queue_seconds", float("nan")),
                             ("total_paise", 1), ("mode", "three"), ("trace", [])):
            bad = case("a", 1)
            bad["result"][field] = value
            with self.assertRaises(ValueError):
                audit([(a, self.log(bad))])
        for args in (dict(utilization=0), dict(startup=[]), dict(cart_lift_pp=float("nan")),
                     dict(contribution=-1), dict(conversion=1.1)):
            with self.assertRaises(ValueError):
                audit([(a, a)], **args)
        with self.assertRaises(ValueError):
            audit([(a, a), (a, a)])
