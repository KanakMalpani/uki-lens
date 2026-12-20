"""Synthetic reports only. Exercise real benchmark checks and restart from disk."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

from eval import temple_watch as watch
from tests.test_temple_benchmark import run_report


TARGET = ["--sample", "3", "--pid", "900000001"]
KEY = "3/900000001"


def pair():
    return [run_report(False), run_report(True)]


class TempleWatchTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(temp) / "temple-watch-8776.json"
        self.enterContext(patch.object(watch.monitor, "HISTORY", Path(temp)/"monitor.json"))
        self.post = self.enterContext(patch.object(watch.bench, "_post"))
        self.sleep = self.enterContext(patch.object(watch.time, "sleep"))
        self.out = self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_one_weak_turn_queues_pair_and_replays_until_twice_clean(self):
        normal, weak = pair()
        weak[1]["results"][0]["views"][1]["yaw"] = -25.9
        weak[1]["face"]["angles"][1] = -25.9
        self.post.side_effect = [normal, weak, *pair(), *pair()]
        self.assertEqual(watch.main(TARGET), 1)
        self.assertEqual(json.loads(self.path.read_text())[KEY]["stage"], "fallback")
        self.assertEqual(watch.main(["--status"]), 1)
        self.assertEqual(self.post.call_count, 2)
        self.assertEqual(watch.main(["--recheck", "--cycles", "3", "--interval", ".5"]), 0)
        self.sleep.assert_called_once_with(.5)
        url = "/api/try?sample=3&ids=900000001&profile=economy"
        self.assertEqual(self.post.call_args_list, [call(8776,url),call(8776,url+"&wide=true")]*3)
        self.assertEqual(json.loads(self.path.read_text()), {})
        rows = [json.loads(s) for s in self.out.getvalue().splitlines()]
        self.assertEqual(rows[0]["gain_degrees"], {"right":1.9, "left":8})
        self.assertEqual(rows[0]["wide"]["paise"], 3)
        self.assertEqual([r["event"] for r in rows if "event" in r],
                         ["failed", "confirming", "recovered"])
        for private in ("private", "/9j/", "session", "images"):
            self.assertNotIn(private, self.out.getvalue()+self.path.read_text())

    def test_continued_failure_resets_confirmation_without_sending_private_data(self):
        self.post.side_effect = [run_report(False), run_report(True, passed=False),
                                 *pair(), OSError("private")]
        self.assertEqual(watch.main(TARGET+["--cycles", "3"]), 1)
        self.assertEqual(self.post.call_count, 5)
        self.assertEqual(json.loads(self.path.read_text())[KEY],
                         dict(stage="original", clean=0, policy=False))
        self.assertIn("still_failing", self.out.getvalue())
        self.assertNotIn("private", self.path.read_text()+self.out.getvalue())

    def test_rechecks_oldest_first_and_never_discards_pending_when_full(self):
        self.post.side_effect = [OSError(), OSError(), OSError()]
        self.assertEqual(watch.main(TARGET), 1)
        self.assertEqual(watch.main(["--pid","900000002"]), 1)
        self.assertIn("sample=3&ids=900000001", self.post.call_args_list[1].args[1])
        self.assertIn("sample=0&ids=900000002", self.post.call_args_list[2].args[1])
        with patch.object(watch, "LIMIT", 2):
            self.post.side_effect = [OSError()]
            self.assertEqual(watch.main(["--pid","900000003"]), 1)
        self.assertEqual(list(json.loads(self.path.read_text())), ["0/900000002", KEY])
        self.assertIn("queue_full", self.out.getvalue())

    def test_no_probe_with_bad_state_non_numeric_inputs_or_nonfinite_cycles(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for args in (["--pid","x"], ["--sample","../photo.jpg","--pid","1"],
                         TARGET+["--cycles","0"], TARGET+["--interval","nan"]):
                with self.assertRaises(SystemExit):
                    watch.main(args)
            self.path.write_text('{"private":{}}')
            with self.assertRaises(SystemExit):
                watch.main(["--recheck"])
        self.post.assert_not_called()
        self.assertNotIn("private", self.out.getvalue())

    def test_missing_closeup_is_an_incident(self):
        normal, wide = pair()
        wide[1]["temples"]["900000001"]["details"][1] = None
        self.post.side_effect = [normal, wide]
        self.assertEqual(watch.main(TARGET), 1)
        self.assertEqual(json.loads(self.path.read_text())[KEY]["stage"], "closeups")
