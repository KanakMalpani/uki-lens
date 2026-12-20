"""Generated JPEGs and a mocked local server. No model or real photos required."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx

from eval import task_gate
from tests.test_monitor import image
from tests.test_release_gate import case
from tryon.lineage import attach_evidence


def batch(ids):
    rows = [case(int(i))["result"]["results"][0] for i in ids]
    for n, row in enumerate(rows):
        row["fit"]["band"] = None
        row["images"] = [image(10 + n * 20 + offset) for offset in (0, 5, 10)]
    data = dict(mode="single", face=dict(angles=[9, -10, 40]), results=rows)
    attach_evidence(data, "single", rows)
    return data


class TaskTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.manifest = root / "tasks.jsonl"
        self.ids = [str(80000000 + i) for i in range(10)]
        self.cases = []
        for n in range(3):
            path = root / f"private-{n}.jpg"
            path.write_bytes(bytes([n]))
            ids = self.ids if n == 0 else self.ids[:1]
            self.cases.append(dict(photo=path.name, lighting="normal" if n else "uneven",
                                   ids=ids, widths_mm={pid: 138 for pid in ids}))
        self.client = Mock()
        self.yaw = self.enterContext(patch.object(task_gate, "_yaw", side_effect=[9, -10, 40] * 40))

    def run_tasks(self, first):
        self.manifest.write_text("\n".join(map(json.dumps, self.cases)))
        self.client.post.side_effect = [first, httpx.Response(200, json=batch(self.ids[:1])),
                                         httpx.Response(200, json=batch(self.ids[:1]))]
        return task_gate.replay(self.client, self.manifest)

    def test_shortlist_one_call_and_private_report(self):
        data = batch(self.ids)
        data["results"].reverse()
        report = self.run_tasks(httpx.Response(200, json=data))
        self.assertTrue(report["passed"])
        self.assertEqual((report["completed"], report["delivered"]), (3, 12))
        self.assertEqual(report["independently_referenced"], 12)
        self.assertNotIn("private", json.dumps(report))
        self.assertNotIn(self.ids[0], json.dumps(report))
        self.assertEqual(self.client.post.call_count, 3)
        self.assertEqual(self.client.post.call_args_list[0].kwargs["params"]["ids"], ",".join(self.ids))

    def test_missing_last_product_fails_whole_task(self):
        report = self.run_tasks(httpx.Response(200, json=batch(self.ids[:-1])))
        self.assertEqual((report["completed"], report["delivered"]), (2, 11))
        self.assertFalse(report["meets_completion_threshold"])
        self.assertFalse(report["passed"])

    def test_dropped_request_never_retried(self):
        report = self.run_tasks(httpx.ReadTimeout("private"))
        self.assertEqual((report["attempts"], report["completed"]), (3, 2))
        self.assertEqual(self.client.post.call_count, 3)
        self.assertNotIn("private", json.dumps(report))

    def test_no_duplicate_selfie_credit(self):
        self.cases[1]["photo"] = self.cases[0]["photo"]
        with self.assertRaises(ValueError):
            self.run_tasks(httpx.Response(400))
        self.client.post.assert_not_called()

    def test_independent_evidence_and_pixels(self):
        ids = self.ids[:4]
        data = batch(ids)
        a, b, c, d = data["results"]
        b["images"][1] = a["images"][1]
        c["evidence"]["requested_pid"] = d["pid"]
        self.assertEqual(task_gate._inspect(data, ids, {d["pid"]: 130}),
                         ["reused_view", "reused_view", "lineage", "reference_mismatch"])

    def test_decoded_pose_overrules_report(self):
        self.yaw.side_effect = [9, 10]
        ids = self.ids[:1]
        self.assertEqual(task_gate._inspect(batch(ids), ids, {}), ["pose"])
