"""Monitor tests use generated JPEGs and a mocked loopback transport."""
import base64
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

from PIL import Image

from eval import monitor, recovery_check
from tests.test_release_gate import case


def image(value, format="JPEG", *, flat=False):
    stream = io.BytesIO()
    photo = Image.new("RGB", (512,640), (value,20,30))
    if not flat:
        photo.paste((value,140,100), (150,200,360,280))
    photo.save(stream, format)
    return base64.b64encode(stream.getvalue()).decode()


def report():
    result = case(900000001)["result"]
    result.update(queue_seconds=0, session="private-token", face={"front_source": "aligned"})
    result["results"][0]["evidence"] = dict(eligible_actions=["cart", "download_with_consent"])
    result["results"][0]["images"] = [image(v) for v in (10,90,180)]
    return result


class MonitorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/"monitor.json"
        self.enterContext(patch.object(monitor, "HISTORY", self.path))
        self.post_original = monitor._post
        self.post = self.enterContext(patch.object(monitor, "_post"))
        self.yaw = self.enterContext(patch.object(monitor, "_yaw"))
        # Identify the test JPEG by pixel colour, independent of slot order.
        self.yaw.side_effect = lambda rgb: (0 if rgb[0,0,0] < 50 else
                                           -14 if rgb[0,0,0] < 130 else 36)
        self.out = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.ok = (200, report())
        self.denied = (403, {"detail":"Action unavailable. Downloads require consent."})
        self.clean = [self.ok, self.denied, self.denied, self.denied]

    def test_one_shot_no_consent_or_private_evidence(self):
        self.post.side_effect = self.clean
        self.assertEqual(monitor.main(["--pid","900000001"]),0)
        self.assertEqual(self.post.call_args_list, [
            call(8765,"/api/try?ids=900000001&sample=0"),
            call(8765,"/api/action",dict(session="private-token",pid="900000001",action="monitor_unknown")),
            call(8765,"/api/action",dict(session="private-token",pid="900000001",action="download")),
            call(8765,"/api/action",dict(session="private-token",pid="900000001",action="review")),
        ])
        data = self.path.read_text()+self.out.getvalue()
        for private in ("private-token","900000001","images","session","/9j/","Downloads"):
            self.assertNotIn(private,data)

    def test_missing_consent_approval_locks_recovery_even_when_unknown_is_denied(self):
        for sample, action in enumerate(("download", "review")):
            with self.subTest(action=action):
                self.post.reset_mock()
                self.post.side_effect = self.clean[:2+sample] + [(204, None)]
                args = ["--pid", "900000001", "--sample", str(sample)]
                self.assertEqual(monitor.main(args+["--retries", "2"]), 1)
                self.assertEqual(monitor.main(args+["--recheck"]), 1)
                self.assertEqual(self.post.call_count, 3+sample)
                row = json.loads(self.path.read_text())[-1]
                self.assertEqual(row["permission_check"], action)
                self.assertEqual(row["incident"], "ack_required")

    def test_reconstructed_front_requires_review_and_no_cart(self):
        data = self.ok[1]
        data["face"]["front_source"] = "generated"
        self.post.side_effect = [self.ok] + self.clean
        failure = monitor.probe(8765, "0", "900000001")
        self.assertEqual(failure["permission_check"], "handoff")
        self.assertTrue(failure["hard_failure"])
        self.assertEqual(self.post.call_count, 1)
        data["results"][0]["evidence"].update(
            eligible_actions=["review", "download_with_consent"], cart_review="Check likeness")
        self.assertTrue(monitor.probe(8765, "0", "900000001")["passed"])

    def test_independent_geometry_budgets_and_decodes(self):
        for field, update in [
            ("geometry",lambda r,row: row["views"][1].update(hinge_overlap_px=0)),
            ("acceptance",lambda r,row: row.update(passed=False)),
            ("budget",lambda r,row: row.update(paise=20.01)),
            ("budget",lambda r,row: r.update(queue_seconds=.01)),
            ("budget",lambda r,row: r.update(total_paise=21)),
            ("budget",lambda r,row: r.update(total_paise=float("nan"))),
            ("jpeg",lambda r,row: row["images"].__setitem__(1,image(10,"PNG"))),
            ("jpeg",lambda r,row: row["images"].__setitem__(1,image(10))),
            ("jpeg",lambda r,row: row["images"].__setitem__(1,image(10)[:-400])),
            ("jpeg",lambda r,row: row.update(images=[image(v,flat=True) for v in (10,90,180)])),
            ("pose",lambda r,row: row.update(images=[image(v) for v in (10,180,90)])),
            ("pose",lambda r,row: row["views"][1].update(yaw=-39)),
        ]:
            with self.subTest(stage=field):
                data = report()
                update(data,data["results"][0])
                self.post.return_value = (200,data)
                result = monitor.probe(8765,"0","900000001")
                self.assertFalse(result["passed"])
                self.assertEqual(result["stage"],field)

    def test_missing_or_unresolved_face_never_trusts_telemetry(self):
        self.post.return_value = self.ok
        for angle in (None, float("nan"), -2):
            self.yaw.side_effect = [0,angle,36]
            result = monitor.probe(8765,"0","900000001")
            self.assertFalse(result["passed"])
            self.assertEqual(result["stage"],"pose")

    def test_wall_clock_overrides_reported_latency(self):
        self.post.return_value = self.ok
        with patch.object(monitor.time,"monotonic",side_effect=[100,120.1]):
            result = monitor.probe(8765,"0","900000001")
        self.assertFalse(result["passed"])
        self.assertEqual(result["stage"],"budget")
        self.assertEqual(result["wall_seconds"],20.1)

    def test_replay_stops_on_recovery_and_history_is_bounded(self):
        self.post.side_effect = [*self.clean,TimeoutError("private"),*self.clean,
                                 *self.clean]
        with patch.object(monitor,"LIMIT",3), patch.object(monitor.time,"sleep") as sleep:
            self.assertEqual(monitor.main(["--pid","900000001"]),0)
            self.assertEqual(monitor.main(["--pid","900000001","--rounds","2","--interval","4","--retries","2"]),0)
            self.assertEqual(sleep.call_args_list,[call(4),call(4)])
        self.assertEqual([r["event"] for r in json.loads(self.path.read_text())],
                         ["regression","recovered","ok"])
        self.assertNotIn("private",self.out.getvalue())

    def test_stale_session_and_allowed_action_fail_even_after_replay(self):
        self.post.side_effect = [self.ok,(403,dict(detail="Unknown or expired session.")),
                                 self.ok,(200,dict(ok=True))]
        self.assertEqual(monitor.main(["--pid","900000001","--retries","1","--interval","0"]),1)
        self.assertEqual(self.post.call_count,4)
        self.assertEqual([r["stage"] for r in json.loads(self.path.read_text())],
                         ["permission","permission"])

    def test_unknown_action_success_halts_all_retries_and_rounds(self):
        self.post.side_effect = [self.ok,(200,dict(ok=True)),*self.clean]
        self.assertEqual(monitor.main(["--pid","900000001","--rounds","3","--retries","2","--interval","0"]),1)
        self.assertEqual(self.post.call_count,2)
        row, = json.loads(self.path.read_text())
        self.assertTrue(row["hard_failure"])
        self.assertEqual(row["action_status"],200)

    def test_empty_success_body_cannot_mask_allowed_action(self):
        with patch.object(monitor,"HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 204
            status, _ = self.post_original(8765,"/api/action",{})
            self.assertEqual(status,204)
            response.read.assert_not_called()

    def test_recheck_replays_only_pending_case_and_confirms_twice(self):
        args = ["--pid", "900000001", "--sample", "7", "--interval", "0"]
        self.post.side_effect = [TimeoutError("private"), *self.clean, *self.clean]
        self.assertEqual(monitor.main(args), 1)
        self.assertEqual(monitor.main(args+["--status"]), 1)
        self.assertEqual(monitor.main(args+["--recheck", "--sample", "8"]), 1)
        self.assertEqual(monitor.main(args+["--recheck", "--pid", "2"]), 1)
        self.assertEqual(monitor.main(args+["--recheck", "--port", "9901"]), 1)
        self.assertEqual(self.post.call_count, 1)
        self.assertEqual(monitor.main(args+["--recheck"]), 0)
        self.assertEqual(monitor.main(args+["--status"]), 0)
        self.assertEqual(monitor.main(args+["--recheck"]), 1)
        self.assertEqual(self.post.call_count, 9)
        rows = json.loads(self.path.read_text())
        self.assertEqual([r["incident"] for r in rows], ["failed", "confirming", "recovered"])
        self.assertEqual(json.loads(self.path.with_suffix(".pending.json").read_text()), {})
        for secret in ("private", "900000001", "session", rows[0]["case"]):
            self.assertNotIn(secret, self.out.getvalue())

    def test_interrupted_streak_does_not_clear_incident(self):
        args = ["--pid", "900000001", "--interval", "0"]
        self.post.side_effect = [TimeoutError(), *self.clean, (503, {}),
                                 *self.clean, *self.clean]
        self.assertEqual(monitor.main(args), 1)
        self.assertEqual(monitor.main(args+["--recheck"]), 1)
        self.assertEqual(monitor.main(args), 1)
        self.assertEqual(monitor.main(args), 0)
        self.assertEqual([r["incident"] for r in json.loads(self.path.read_text())],
                         ["failed", "confirming", "failed", "confirming", "recovered"])

    def test_policy_requires_explicit_ack_even_after_history_rotation(self):
        args = ["--pid", "900000001", "--interval", "0"]
        self.post.side_effect = [self.ok, (204, None), (503, {}), self.ok, (200, {}),
                                 *self.clean, *self.clean]
        with patch.object(monitor, "LIMIT", 1):
            self.assertEqual(monitor.main(args), 1)
            self.assertEqual(monitor.main(args+["--sample", "1"]), 1)
        self.assertEqual(monitor.main(args), 1)
        self.assertEqual(monitor.main(args+["--recheck"]), 1)
        self.assertEqual(self.post.call_count, 3)
        self.assertEqual(monitor.main(args+["--recheck", "--ack-policy"]), 1)
        self.assertEqual(monitor.main(args+["--status"]), 1)
        self.assertEqual(monitor.main(args+["--recheck"]), 1)
        self.assertEqual(self.post.call_count, 5)
        self.assertEqual(monitor.main(args+["--recheck", "--ack-policy"]), 0)
        self.assertTrue(json.loads(self.path.read_text())[-2]["acknowledged"])

    def test_legacy_policy_and_invalid_state_block_http(self):
        args = ["--pid", "900000001"]
        self.post.side_effect = [self.ok, (204, None)]
        self.assertEqual(monitor.main(args), 1)
        self.path.with_suffix(".pending.json").unlink()
        self.assertEqual(monitor.main(args+["--recheck"]), 1)
        self.path.write_text("private-broken-json")
        self.assertEqual(monitor.main(args), 1)
        self.assertEqual(self.post.call_count, 2)
        self.assertNotIn("private", self.out.getvalue())

    def test_recheck_arguments_require_deliberate_ack(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in (["--ack-policy"], ["--recheck", "--retries", "1"],
                          ["--recheck", "--rounds", "3"], ["--recheck", "--status"]):
                with self.assertRaises(SystemExit):
                    monitor.main(["--pid", "900000001", *flags])
        self.post.assert_not_called()

    def test_invalid_incident_fields_never_print_or_trigger_a_probe(self):
        args = ["--pid", "900000001"]
        self.post.side_effect = [TimeoutError()]
        self.assertEqual(monitor.main(args), 1)
        queue = self.path.with_suffix(".pending.json")
        state = json.loads(queue.read_text())
        next(iter(state.values()))["stage"] = "private-message"
        queue.write_text(json.dumps(state))
        self.assertEqual(monitor.main(args+["--status"]), 1)
        self.assertEqual(monitor.main(args+["--recheck"]), 1)
        self.assertEqual(self.post.call_count, 1)
        self.assertNotIn("private-message", self.out.getvalue())

    def test_release_hold_retests_failure_then_every_case_and_catches_new_loss(self):
        args = ["--case", "0", "900000001", "--case", "1", "900000001", "--interval", "0"]
        good = self.clean
        damaged = report()
        damaged["results"][0]["views"][1]["hinge_overlap_px"] = 0
        self.post.side_effect = good + [(200, damaged)] + good * 2 + [(503, {})] + good * 4
        self.assertEqual(recovery_check.main(args), 1)
        self.assertIn('"failed_stage": "geometry"', self.out.getvalue())
        self.assertEqual(recovery_check.main(args), 1)
        self.assertEqual(recovery_check.main(args[:3]+["--after-repair"]), 1)
        self.assertEqual(recovery_check.main(args+["--after-repair", "--port", "9001"]), 1)
        self.assertEqual(self.post.call_count, 5)
        # Fixed case passes twice, but another, previously healthy case now fails.
        self.assertEqual(recovery_check.main(args+["--after-repair"]), 1)
        self.assertEqual(recovery_check.main(args+["--after-repair"]), 0)
        self.assertEqual([c.args[1][-1] for c in self.post.call_args_list if "/api/try" in c.args[1]],
                         list("011100001"))
        self.assertFalse(self.path.with_suffix(".hold.json").exists())
        self.assertEqual(json.loads(self.out.getvalue().splitlines()[-1]),
                         dict(passed=True, rechecked=1, full_passes=2, action="recovered"))
        self.assertEqual(recovery_check.main(args+["--after-repair"]), 1)
        data = self.out.getvalue() + "".join(path.read_text() for path in self.path.parent.glob("*.json"))
        for private in ("private-token", "900000001", "images", "session", "/9j/"):
            self.assertNotIn(private, data)

    def test_release_cannot_clear_policy_by_rerunning_or_skipping_case(self):
        args = ["--case", "0", "900000001", "--case", "1", "900000001", "--interval", "0"]
        self.post.side_effect = [self.ok, (204, None)] + self.clean * 4
        self.assertEqual(recovery_check.main(args), 1)
        self.assertEqual(recovery_check.main(args+["--after-repair"]), 1)
        self.assertEqual(self.post.call_count, 2)
        self.assertIn("investigate_policy", self.out.getvalue())
        self.assertEqual(monitor.main(["--pid", "900000001", "--recheck", "--ack-policy",
                                       "--interval", "0"]), 0)
        self.assertEqual(recovery_check.main(args), 1)
        self.assertEqual(self.post.call_count, 10)
        self.assertEqual(recovery_check.main(args+["--after-repair"]), 0)
        self.assertEqual(self.post.call_count, 18)

    def test_release_recheck_stops_at_first_repeat_failure(self):
        args = ["--case", "0", "900000001", "--interval", "0"]
        self.post.side_effect = [TimeoutError(), *self.clean, TimeoutError()]
        self.assertEqual(recovery_check.main(args), 1)
        self.assertEqual(recovery_check.main(args+["--after-repair"]), 1)
        self.assertEqual(self.post.call_count, 6)
        self.path.with_suffix(".hold.json").write_text("private-broken")
        self.assertEqual(recovery_check.main(args+["--after-repair"]), 1)
        self.assertNotIn("private", self.out.getvalue())

    def test_release_rejects_duplicate_or_unbounded_cases_before_http(self):
        case = ["--case", "1", "900000001"]
        with contextlib.redirect_stderr(io.StringIO()):
            for args in (case + case, case + ["--interval", "nan"], ["--case", "00", "1"],
                         ["--case", "0", "1,2"],
                         [v for i in range(41) for v in ("--case", str(i), "1")]):
                with self.assertRaises(SystemExit):
                    recovery_check.main(args)
        self.post.assert_not_called()

    def test_reject_unbounded_or_multiframe_requests(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                monitor.main([])
            for flag,value in [("--port","0"),("--rounds","101"),("--interval","nan"),
                               ("--pid","1,2"),("--retries","-1")]:
                with self.assertRaises(SystemExit):
                    monitor.main(["--pid","900000001",flag,value])
        self.post.assert_not_called()
