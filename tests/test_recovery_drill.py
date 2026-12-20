"""Keep the API, approval policy, product store and JPEG checks real. Stub inference."""
import base64
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from eval import recovery_drill as drill
from tests.test_monitor import report
from tryon.engine import Engine


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.front, self.face = root / "private-front.png", root / "private-selfie.jpg"
        self.front.write_bytes(b"private-product")
        self.face.write_bytes(b"private-selfie")
        self.enterContext(patch("tryon.engine.ensure_assets"))
        self.enterContext(patch("tryon.engine.Vision"))
        self.enterContext(patch.object(Engine, "run", autospec=True, side_effect=self.infer))
        self.review = True
        self.stores = []

    def infer(self, engine, blob, ids, images):
        self.assertEqual(blob, self.face.read_bytes())
        self.assertEqual(ids, ["1"])
        self.assertTrue(images)
        self.stores.append(engine.product_memory)
        frame = engine.frames["1"]
        self.assertNotEqual(frame.front.resolve(), self.front.resolve())
        ok = frame.front.read_bytes() == b"private-product"
        event = engine.product_memory.route("1")
        engine.product_memory.finish(frame, event, extraction_failed=not ok, errors=[], verified=ok)
        data = report()
        data.update(session=f"private-token-{ok}", trace=[], face=dict(isolated_foreground=self.review))
        row = data["results"][0]
        row.update(pid="1", passed=ok, product_memory=event, asset_cached=False)
        if not ok:
            row.pop("images")
            row.update(reason="private-error", views=[])
        elif engine.temple_preview:
            details = []
            for level in (75,150):
                output = io.BytesIO()
                tile = Image.new("RGB",(760,592),(level,20,40))
                tile.paste((5,5,5),(0,0,160,320))
                tile.save(output,"JPEG")
                details.append(base64.b64encode(output.getvalue()).decode())
            data["temples"] = {"1":dict(details=details,photo=bool(frame.temple),panel=False)}
        return data

    def test_preview_reopens_same_product_and_redacts_the_details(self):
        folder = self.face.parent/"PID"/"33"
        folder.mkdir(parents=True)
        front = folder/"front.png"
        front.write_bytes(self.front.read_bytes())
        Image.new("RGB",(512,512),"white").save(folder/"temple.png")
        result = drill.run(front,self.face,temple_preview=True,require_review=True)
        self.assertTrue(result["passed"],result)
        self.assertEqual(result["temple_preview"],
                         dict(decoded_details=2,side_photo=True,panel_visible=False))
        self.assertNotIn("/9j/",json.dumps(result))
        self.assertNotIn("private",json.dumps(result))
        self.assertEqual(result["actions"]["before_review"],403)

    def test_preview_rejects_missing_or_repeated_turns(self):
        from types import SimpleNamespace
        frame = SimpleNamespace(temple=None)
        for details in ([], ["a","a"], [None,"b"]):
            with self.assertRaisesRegex(drill.DrillFailure, "distinct_temple_details"):
                drill._check_details(frame, {"1":dict(photo=False,panel=False,details=details)})

    def test_reopened_store_guard_and_privacy(self):
        result = drill.run(self.front, self.face, require_review=True)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["actions"], dict(cart_failed=403, unknown_action=403,
                         before_review=403, simulated_confirmation=200, cart_accepted=200))
        self.assertIsNot(self.stores[0], self.stores[1])
        self.assertFalse(self.stores[0].path.exists())
        self.assertEqual(self.front.read_bytes(), b"private-product")
        for value in ("private", "/9j/", "digest", "session", "images"):
            self.assertNotIn(value, json.dumps(result))

    def test_ordinary_cart_and_required_exception(self):
        self.review = False
        result = drill.run(self.front, self.face)
        self.assertTrue(result["passed"], result)
        self.assertNotIn("simulated_confirmation", result["actions"])
        result = drill.run(self.front, self.face, require_review=True)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failed_check"], "choose_a_review_case")

    def test_unexpected_permission_fails_before_cart(self):
        from tryon.api import allow_action

        def allow_unknown(name, *args):
            return True if name == "unknown" else allow_action(name, *args)

        with patch("tryon.api.allow_action", side_effect=allow_unknown):
            result = drill.run(self.front, self.face)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failed_check"], "unknown_action")
        self.assertNotIn("cart_accepted", result["actions"])

    def test_exception_is_redacted(self):
        with patch.object(drill, "ProductMemory", side_effect=OSError("private-location")):
            result = drill.run(self.front, self.face)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failed_check"], "OSError")
        self.assertNotIn("private", json.dumps(result))
