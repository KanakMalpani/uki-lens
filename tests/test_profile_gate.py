"""Exercise the real multipart preview route without networking or models."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient

from eval import profile_gate as gate
from tests.test_monitor import image
from tryon.api import create_app
from tryon.face import Reject


def preview(right=-55, left=65):
    return dict(pid="12345", target=60, mode="three", complete=True,
                seconds=1.1, loaded_paise=8.76,
                front=dict(yaw=1, source="supplied", image=image(10)),
                views=[dict(yaw=right, source="generated", image=image(90)),
                       dict(yaw=left, source="supplied", image=image(180))])


class ProfileGateTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.manifest = root / "private.jsonl"
        self.files = {slot: f"secret-{slot}.jpg" for slot in gate.SLOTS}
        for slot, name in self.files.items():
            (root / name).write_bytes(slot.encode())
        self.line = json.dumps(dict(pid="12345", **self.files)) + "\n"
        self.render = Mock()
        engine = SimpleNamespace(root=root, frames={"12345": None}, deep_turn=self.render,
                                 deep_preview=True, temple_preview=True)
        self.client = self.enterContext(TestClient(create_app(engine)))

    def test_delivery_angles_and_fallback_are_separate(self):
        self.manifest.write_text(self.line * 3)
        shallow = preview(left=23)
        shallow["views"][1]["fallback"] = True
        self.render.side_effect = [preview(), shallow, preview(-54.9, 65.1)]
        result = gate.replay(self.client, self.manifest)
        self.render.assert_called_with(b"front", "12345", 60,
                                       {"right": b"right", "left": b"left"}, complete=True)
        self.assertEqual(result["completed"], 3)
        self.assertEqual(result["both_in_band"], 1)
        self.assertEqual(result["reported_fallback_turns"], 1)
        self.assertEqual(result["unknown_fallback_turns"], 5)
        self.assertEqual(result["shallow_supplied_turns"], 1)
        self.assertEqual(result["rows"][0]["engine_loaded_paise"], 8.76)

    def test_charge_rejection_and_partial_and_hide_private_fields(self):
        self.manifest.write_text(self.line * 3)
        partial = preview()
        partial["complete"] = False
        partial["views"][1] = dict(image=None, yaw=None, warning="secret-photo")
        self.render.side_effect = [preview(), Reject("secret issue", "wrong_side"), partial]
        with patch.object(gate, "perf_counter", side_effect=[0, 21, 21, 22, 22, 24]):
            result = gate.replay(self.client, self.manifest)
        self.assertEqual((result["attempts"], result["completed"], result["completed_within_20s"]),
                         (3, 1, 0))
        self.assertAlmostEqual(result["wall_loaded_paise_per_complete"], gate.price(24)/.6)
        self.assertEqual([r["outcome"] for r in result["rows"]], ["complete", "rejected", "partial"])
        self.assertEqual(result["rows"][1]["code"], "wrong_side")
        for token in ("secret", "12345", "/9j/", "private.jsonl"):
            self.assertNotIn(token, json.dumps(result))

    def test_untrusted_preview_cannot_claim_delivery(self):
        for change in (dict(yaw=58), dict(image=image(10)), dict(image="broken"),
                       dict(source="secret"), dict(yaw=True), dict(image=None)):
            data = preview()
            data["views"][0].update(change)
            with self.assertRaises(ValueError):
                gate._inspect(data, "12345")

    def test_failed_and_reviewed_work_is_charged_to_qualifying_sets(self):
        self.manifest.write_text(self.line * 4)
        self.render.side_effect = [preview(), preview(left=40), dict(preview(), review_required=True),
                                   Reject("secret issue", "wrong_side")]
        with patch.object(gate, "perf_counter", side_effect=[0, 2, 2, 4, 4, 6, 6, 7]):
            result = gate.replay(self.client, self.manifest)
        self.assertFalse(result["passed"])
        self.assertEqual(result["completed"], 3)
        self.assertEqual(result["completed_requiring_review"], 1)
        self.assertEqual(result["qualified"], 1)
        self.assertAlmostEqual(result["wall_loaded_paise_per_qualified"], gate.price(7) / .60)

    def test_selected_rate_and_reported_price_must_both_pass(self):
        self.manifest.write_text(self.line)
        self.render.return_value = preview()
        result = gate.replay(self.client, self.manifest, hourly=5)
        row, = result["rows"]
        self.assertLess(row["engine_loaded_paise"], 20)
        self.assertLess(gate.price(1.1, 5), 20)
        self.assertGreater(row["selected_rate_loaded_paise"], 20)
        self.assertEqual(result["completed_within_20_loaded_paise"], 0)
        self.assertIsNone(result["wall_loaded_paise_per_qualified"])
        self.assertFalse(result["passed"])

    def test_missing_and_unpriced_rows_are_not_dropped(self):
        self.manifest.write_text(self.line + self.line.replace("secret-front.jpg", "../secret.jpg")
                                 + "bad input\n" + self.line)
        client = Mock()
        client.post.side_effect = [httpx.Response(200, json=preview()), httpx.ReadTimeout("secret")]
        result = gate.replay(client, self.manifest)
        self.assertEqual(client.post.call_count, 2)
        self.assertEqual(result["attempts"], 4)
        self.assertEqual(result["completed"], 1)
        self.assertIsNone(result["wall_loaded_paise_per_complete"])
        self.assertIsNone(result["wall_loaded_paise_per_qualified"])
        self.assertNotIn("secret", json.dumps(result))

    def test_cli_gate_and_loopback_only(self):
        self.manifest.write_text(self.line)
        with patch.object(gate.httpx, "Client") as client, patch("builtins.print"):
            post = client.return_value.__enter__.return_value.post
            for data, expected in [(preview(), 0), (preview(left=54), 1),
                                   (dict(preview(), review_required=True), 1),
                                   (dict(preview(), review_required="no"), 1),
                                   (dict(preview(), seconds=3), 1),
                                   (dict(preview(), loaded_paise=20.01), 1)]:
                post.return_value = httpx.Response(200, json=data)
                self.assertEqual(gate.main([str(self.manifest)]), expected)
            client.assert_called_with(base_url="http://127.0.0.1:8765", timeout=95,
                                      trust_env=False, follow_redirects=False)
