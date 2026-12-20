import os
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tryon.engine import Engine
from tryon.face import Portrait, Reject
from tryon.product_memory import ProductMemory


class ProductMemoryTests(unittest.TestCase):
    """Real cache, gates, disk and restart. No models or shopper data needed."""

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "data" / "memory.sqlite3"
        self.front = self.root / "PID" / "42" / "front.jpg"
        self.front.parent.mkdir(parents=True)
        self.front.write_bytes(b"first-product")
        self.enterContext(patch("tryon.engine.ensure_assets"))
        self.vision = self.enterContext(patch("tryon.engine.Vision")).return_value
        self.vision.studio.hardware = "cpu"
        self.vision.prepare.return_value = (None, None, np.ones(1), {})
        self.vision.feature.return_value = np.ones(1)
        views = []
        for yaw in (0, -22, 23):
            pts = np.zeros((478, 3), np.float32)
            pts[[468, 234]] = [10, 60, 0]
            pts[[473, 454]] = [110, 60, 0]
            pts[1, 0] = 60 + yaw
            views.append(Portrait(np.zeros((120, 120, 3), np.uint8), pts, yaw, 1.))
        self.vision.portraits.return_value = views, None
        self.enterContext(patch("tryon.engine.read_photo", return_value=None))
        self.enterContext(patch("tryon.engine.display_light", side_effect=lambda image, *_: image))
        self.cut = self.enterContext(patch("tryon.engine.cutout", return_value=(None,) * 5))
        self.enterContext(patch("tryon.engine.fit", return_value={"ratio": 1.}))
        self.enterContext(patch("tryon.engine.rim_source"))
        rim = np.zeros((120, 120), np.float32)
        rim[50:54, 10:110] = 1
        image = np.repeat((rim * 64).astype(np.uint8)[:, :, None], 3, axis=2)
        self.projection = SimpleNamespace(
            image=image, rim=rim, texture=image.copy(), support=rim > 0,
            lens=np.ones_like(rim), arm_px=35, hinge_overlap_px=4, rim_connected=.99,
            tint=False, ear_contact="ear", ear_gap_px=1.)
        self.enterContext(patch("tryon.engine.render", return_value=self.projection))

    def attempt(self, engine):
        return engine.run(b"private-selfie", ["42"], images=True)["results"][0]

    def test_economy_keeps_the_persistent_product_recheck(self):
        engine = Engine(self.root, economy=True, product_memory_path=self.path)
        self.vision.prepare.return_value += (SimpleNamespace(turns=None),)
        self.vision.readers.return_value = (self.vision,)*3
        self.projection.hinge_overlap_px = 0
        failed = self.attempt(engine)
        self.assertEqual(failed["product_memory"]["check"],"hinge")
        self.assertNotIn("images",failed)
        self.projection.hinge_overlap_px = 4
        recovered = self.attempt(engine)
        self.assertFalse(recovered["asset_cached"])
        self.assertEqual(recovered["product_memory"]["status"],"recovered")
        self.assertEqual(self.cut.call_count,2)

    def test_disabled_by_default(self):
        engine = Engine(self.root)
        self.projection.hinge_overlap_px = 0
        self.assertNotIn("product_memory", self.attempt(engine))
        self.assertFalse(self.path.exists())

    def test_failed_hinge_forces_extraction_until_all_three_pass(self):
        engine = Engine(self.root, product_memory_path=self.path)
        self.assertTrue(self.attempt(engine)["passed"])
        self.assertEqual(engine.product_memory.summary()["tracked_products"], 0)
        self.projection.hinge_overlap_px = 0
        failed = self.attempt(engine)
        self.assertTrue(failed["asset_cached"])
        self.assertFalse(failed["passed"])
        self.assertNotIn("images", failed)
        self.assertEqual(failed["product_memory"]["check"], "hinge")
        self.assertEqual(ProductMemory(self.path).summary()["pending_pids"], ["42"])
        repeated = self.attempt(engine)
        self.assertFalse(repeated["asset_cached"])
        self.assertFalse(repeated["passed"])
        self.assertEqual(repeated["product_memory"]["status"], "flagged")
        self.assertEqual(repeated["product_memory"]["catalogue_photos"], "unchanged")

        # Replace the source without altering the cache key.
        stamp = self.front.stat().st_mtime_ns
        self.front.write_bytes(b"fixed-product")
        os.utime(self.front, ns=(stamp, stamp))
        self.projection.hinge_overlap_px = 4
        recovered = self.attempt(engine)
        self.assertFalse(recovered["asset_cached"])
        self.assertTrue(recovered["passed"])
        self.assertEqual(len(recovered["views"]), 3)
        record = recovered["product_memory"]
        self.assertEqual(record["previous_digest"], failed["product_memory"]["digest"])
        self.assertNotEqual(record["previous_digest"], record["digest"])
        self.assertEqual(record["status"], "recovered")
        self.assertEqual(record["catalogue_photos"], "changed")
        self.assertTrue(self.attempt(engine)["asset_cached"])
        self.assertEqual(self.cut.call_count, 3)
        self.assertEqual(ProductMemory(self.path).summary(), dict(
            available=True, limit=256, tracked_products=1, pending_pids=[],
            failures=2, rechecks=2, recovered=1))

    def test_restart_retries_without_recording_personal_failures_or_raw_text(self):
        engine = Engine(self.root, product_memory_path=self.path)
        self.vision.prepare.side_effect = Reject("photo-private", "no_face")
        self.assertFalse(self.attempt(engine)["passed"])
        self.vision.prepare.side_effect = None
        self.vision.feature.return_value = np.zeros(1)
        self.assertFalse(self.attempt(engine)["passed"])
        self.assertEqual(engine.product_memory.summary()["tracked_products"], 0)
        # The identity-only failure left a valid cutout in the ordinary cache.
        engine.assets.clear()
        self.cut.side_effect = Reject("catalogue-private")
        self.assertEqual(self.attempt(engine)["product_memory"]["check"], "extraction")
        self.cut.side_effect = None
        restarted = Engine(self.root, product_memory_path=self.path)
        failed = self.attempt(restarted)
        self.assertFalse(failed["passed"])
        self.assertEqual(failed["product_memory"]["status"], "pending")
        self.vision.feature.return_value = np.ones(1)
        self.assertEqual(self.attempt(restarted)["product_memory"]["status"], "recovered")
        for value in (b"private", b"first-product", b"Identity uncertain"):
            self.assertNotIn(value, self.path.read_bytes())

    def test_retention_prefers_pending_cases_and_bounds_even_unresolved_rows(self):
        memory = ProductMemory(self.path)
        memory.limit = 2
        for pid in ("1", "2", "3", "4"):
            frame = SimpleNamespace(pid=pid, front=self.front, temple=None, alternatives=())
            memory.finish(frame, memory.route(pid), extraction_failed=True, errors=[], verified=False)
            if pid == "2":
                memory.finish(frame, memory.route(pid), extraction_failed=False, errors=[], verified=True)
            if pid == "3":
                self.assertEqual(memory.summary()["pending_pids"], ["1", "3"])
        self.assertEqual(memory.summary()["pending_pids"], ["3", "4"])

    def test_unavailable_catalogue_revision_is_unknown_and_stays_pending(self):
        memory = ProductMemory(self.path)
        frame = SimpleNamespace(pid="42",front=self.root/"missing",temple=None,alternatives=())
        for _ in range(2):
            event = memory.route(frame.pid)
            memory.finish(frame,event,extraction_failed=True,errors=[],verified=False)
        self.assertEqual(event["catalogue_photos"],"unknown")
        self.assertEqual(memory.summary()["pending_pids"],["42"])

    def test_unavailable_history_cannot_grant_release(self):
        engine = Engine(self.root, product_memory_path=self.path)
        self.assertTrue(self.attempt(engine)["passed"])
        self.projection.rim_connected = .5
        with patch.object(engine.product_memory, "_connect", side_effect=sqlite3.OperationalError):
            failed = self.attempt(engine)
            self.assertFalse(failed["passed"])
            self.assertFalse(failed["asset_cached"])
            self.assertEqual(failed["product_memory"]["status"], "unavailable")
            self.assertFalse(engine.product_memory.summary()["available"])

    def test_bad_database_at_startup_requires_fresh_checks_and_preserves_file(self):
        self.path.parent.mkdir()
        self.path.write_bytes(b"unrelated file")
        engine = Engine(self.root, product_memory_path=self.path)
        self.assertFalse(engine.product_memory.summary()["available"])
        self.assertTrue(self.attempt(engine)["passed"])
        checked = self.attempt(engine)
        self.assertFalse(checked["asset_cached"])
        self.assertEqual(checked["product_memory"]["status"], "unavailable")
        self.assertEqual(self.path.read_bytes(), b"unrelated file")
