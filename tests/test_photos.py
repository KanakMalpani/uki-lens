"""Deterministic photo gates and view routing, without loading any models."""
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from tryon.engine import Engine
from tryon.face import Portrait, Reject, Vision, adjust_exposure, check_distance


class PhotoQualityTests(unittest.TestCase):
    def test_distance_accounts_for_pixel_count_and_fraction_of_photo(self):
        for side, edge in [(95, 400), (154, 1000), (200, 2000)]:
            with self.subTest(side=side):
                with self.assertRaises(Reject) as caught:
                    check_distance(side, edge)
                self.assertEqual(caught.exception.code, "too_far")
        for side, edge in [(96, 400), (155, 1000), (220, 2000)]:
            check_distance(side, edge)

    @staticmethod
    def face(low, high, background=128):
        # Alternating bands preserve sharp edges after downsampling.
        image = np.full((640, 640, 3), background, np.uint8)
        image[200:410, 220:420] = np.where(np.arange(200)[:, None] % 10 < 5, low, high)
        return image

    def test_face_exposure_rejections_ignore_background(self):
        for low, high, background, code in [
            (0, 30, 255, "too_dark"),
            (45, 50, 255, "too_dark"),
            (240, 250, 0, "glare"),
            (100, 255, 0, "glare"),
            (120, 124, 0, "low_contrast"),
        ]:
            with self.subTest(low=low, high=high):
                with self.assertRaises(Reject) as caught:
                    adjust_exposure(self.face(low, high, background))
                self.assertEqual(caught.exception.code, code)

    def test_recoverable_exposure_keeps_detail_and_reports_original_light(self):
        for level, direction in [(70, 1), (130, 0), (215, -1)]:
            with self.subTest(level=level):
                image = self.face(level - 20, level + 20)
                corrected, metrics = adjust_exposure(image)
                self.assertEqual(metrics["luminance"], level)
                self.assertEqual(np.sign(1 - metrics["gamma"]), direction)
                self.assertEqual(np.sign(corrected[200:410, 220:420].mean() - level), direction)
                self.assertGreaterEqual(metrics["sharpness"], 5)
                if direction == 0:
                    np.testing.assert_array_equal(corrected, image)


def portrait(angle, identity=.9):
    points = np.zeros((478, 3), np.float32)
    points[473, 0] = 100
    points[1, 0] = angle
    return Portrait(None, points, angle, identity)


class PhotoRoutingTests(unittest.TestCase):
    def setUp(self):
        self.engine = engine = Engine.__new__(Engine)
        engine.hourly = 1.861
        engine.frames = {"1": object()}
        engine.lock = threading.Lock()
        engine.admission = threading.BoundedSemaphore(6)
        engine.product = Mock(return_value=((None,) * 4, False))
        self.vision = vision = engine.vision = Vision.__new__(Vision)
        vision.studio = Mock(hardware="cpu")
        vision.prepare = Mock(side_effect=lambda photo, **kw: (photo, None, photo, {}))
        vision.portraits = Mock()
        self.views = {b"front": portrait(0), b"right": portrait(-24), b"left": portrait(23)}
        vision.portrait = Mock(side_effect=lambda source, ref: self.views[source])
        self.sides = {"left": b"left", "right": b"right"}
        self.enterContext(patch("tryon.engine.read_photo", side_effect=lambda blob: blob))
        self.enterContext(patch("tryon.engine.fit", return_value={}))
        self.enterContext(patch("tryon.engine.rim_source", return_value=None))
        self.render = self.enterContext(patch("tryon.engine.render", return_value=SimpleNamespace(image=None)))
        self.enterContext(patch("tryon.engine.inspect", return_value=({}, [])))
        self.enterContext(patch("tryon.engine.encode", return_value="encoded"))
        self.clock = self.enterContext(patch("tryon.engine.time")).perf_counter
        self.clock.return_value = 0.

    def test_queue_is_bounded_and_timeout_frees_admission(self):
        for _ in range(6):
            self.assertTrue(self.engine.admission.acquire(blocking=False))
        with self.assertRaises(Reject) as error:
            self.engine.run(b"front",["1"])
        self.assertEqual(error.exception.code,"busy")
        self.engine.admission.release()
        self.engine.lock = Mock()
        self.engine.lock.acquire.return_value = False
        with self.assertRaises(Reject) as error:
            self.engine.run(b"front",["1"])
        self.assertEqual(error.exception.code,"busy")
        self.engine.lock.acquire.assert_called_once_with(timeout=6)
        self.engine.lock.release.assert_not_called()
        self.vision.prepare.assert_not_called()
        self.assertTrue(self.engine.admission.acquire(blocking=False))

    def test_queue_consumes_the_existing_deadline_even_if_inference_is_fast(self):
        def wait(timeout):
            self.clock.return_value = 5.
            return True
        def slow_turns(*args):
            self.clock.return_value = 20.1
            return [portrait(0),portrait(-25),portrait(23)], b"front"
        self.engine.lock = Mock()
        self.engine.lock.acquire.side_effect = wait
        self.vision.portraits.side_effect = slow_turns
        self.engine.hourly = .1
        report = self.engine.run(b"front",["1"],images=True)
        self.assertEqual(report["queue_seconds"],5.)
        self.assertLess(report["total_seconds"],20.)
        self.assertFalse(report["results"][0]["passed"])
        self.assertNotIn("images",report["results"][0])
        self.engine.lock.release.assert_called_once()

    def three(self):
        report = self.engine.run(b"front", ["1"], sides=self.sides)
        self.assertEqual(report["mode"], "three")
        self.vision.portraits.assert_not_called()
        self.vision.studio.turns.assert_not_called()
        return report

    def test_three_supplied_views_use_front_reference_without_synthesis(self):
        report = self.three()
        self.assertTrue(report["results"][0]["passed"])
        self.assertEqual(self.vision.prepare.call_args_list, [
            call(b"front"), call(b"right", turned=True), call(b"left", turned=True)])
        self.assertEqual(self.vision.portrait.call_args_list, [
            call(b"front", b"front"), call(b"right", b"front"), call(b"left", b"front")])
        self.assertEqual([c.args[0].angle for c in self.render.call_args_list], [0, -24, 23])

    def configure_economy(self):
        self.vision.readers = Mock(return_value=(self.vision,Mock(),Mock()))
        self.vision.prepare.side_effect = lambda photo,**kw: (photo,None,photo,{},SimpleNamespace(turns=None,source=photo))
        self.vision.portrait.side_effect = lambda source,ref,**kw: self.views[source]

    def test_economy_supplied_views_match_slots_and_use_original_reference(self):
        self.configure_economy()
        report = self.engine.run(b"front",["1"],sides=self.sides,economy=True,images=True)
        self.assertEqual(report["profile"],"economy")
        self.vision.studio.turns.assert_not_called()
        self.vision.portraits.assert_not_called()
        for slot,invocation in zip((b"front",b"right",b"left"),self.vision.portrait.call_args_list,strict=True):
            self.assertEqual(invocation.args,(slot,b"front"))
            self.assertEqual(invocation.kwargs["front_masks"].source,slot)
        self.assertEqual(report["results"][0]["images"],["encoded"]*3)
        self.assertEqual(report["face"]["angles"],[0,-24,23])

    def test_economy_denies_identity_failure_before_any_release(self):
        self.configure_economy()
        self.views[b"left"].identity = .1
        report = self.engine.run(b"front",["1"],sides=self.sides,economy=True,images=True)
        self.assertEqual(report["retake"]["code"],"identity")
        self.assertEqual(report["retake"]["slot"],"left")
        self.assertIsNone(report["loaded_per_delivered_paise"])
        self.assertNotIn("images",report["results"][0])
        self.render.assert_not_called()

    def test_economy_accounts_for_failed_prefetch_and_verifies_every_view_in_order(self):
        self.configure_economy()
        self.engine.frames["2"] = object()
        self.engine.product.side_effect = [OSError(), ((None,)*4,False)]
        self.vision.portraits.return_value = (list(self.views.values()),b"front")
        def verify(reader,ref,view,output,measure):
            self.clock.return_value = .9
            return dict(yaw=view.angle),[]
        with patch("tryon.engine.inspect",side_effect=verify):
            report = self.engine.run(b"front",["1","2"],images=True,economy=True)
        first,second = report["results"]
        self.assertFalse(first["passed"])
        self.assertNotIn("images",first)
        self.assertTrue(second["passed"])
        self.assertEqual([v["yaw"] for v in second["views"]],[0,-24,23])
        self.assertAlmostEqual(report["loaded_per_delivered_paise"],report["total_paise"]/.6,places=4)

    def test_incomplete_set_never_falls_back_to_synthesis(self):
        with self.assertRaises(Reject) as caught:
            self.engine.run(b"front", ["1"], sides={"left": b"left"})
        self.assertEqual(caught.exception.code, "missing_view")
        self.vision.prepare.assert_not_called()
        self.vision.studio.turns.assert_not_called()

    def assert_retake(self, slot, code):
        report = self.three()
        self.assertEqual(report["retake"]["slot"], slot)
        self.assertEqual(report["retake"]["code"], code)
        self.assertFalse(report["results"][0]["passed"])
        self.engine.product.assert_not_called()

    def test_repeated_front_or_side(self):
        self.sides["left"] = b"right"
        self.assert_retake("left", "duplicate")
        self.sides["right"] = b"front"
        self.assert_retake("right", "duplicate")

    def test_wrong_side_and_unverified_identity(self):
        self.views[b"left"] = portrait(-23)
        self.assert_retake("left", "wrong_side")
        self.views[b"left"] = portrait(23)
        for identity in (.3, float("nan")):
            with self.subTest(identity=identity):
                self.views[b"right"] = portrait(-24, identity)
                self.assert_retake("right", "identity")

    def test_final_landmark_gate_attributes_retake_to_supplied_side(self):
        self.views[b"right"].points[473, 0] = 40
        self.assert_retake("right", "too_far")

    def test_weak_selfie_turn_retries_once_and_preserves_strong_side(self):
        self.vision.portraits.return_value = ([portrait(0), portrait(-13), portrait(22)], b"crop")
        self.vision.studio.turns.return_value = [b"crop", b"left", b"right"]
        report = self.engine.run(b"front", ["1"])
        self.vision.studio.turns.assert_called_once_with(b"crop", preserve_front=True, turn_degrees=24.)
        self.assertEqual(report["face"]["angles"], [0, -24, 22])
        self.assertTrue(report["results"][0]["passed"])

    def test_preserved_front_retries_with_a_different_target(self):
        front = b"front"
        self.vision.portraits.return_value = ([portrait(0), portrait(-16), portrait(22)], front)
        self.vision.studio.turns.return_value = [front, b"right", b"left"]
        report = self.engine.run(front, ["1"])
        self.vision.studio.turns.assert_called_once_with(front, preserve_front=True, turn_degrees=30.)
        self.assertEqual(report["face"]["angles"], [0, -24, 22])

    def test_invalid_first_turn_cannot_bypass_retry_identity_threshold(self):
        self.vision.portraits.return_value = ([portrait(0), portrait(-8, .56), portrait(22)], b"crop")
        self.vision.studio.turns.return_value = [b"crop", b"right", b"left"]
        # Above the general identity floor, below the stricter recovery floor.
        self.views[b"right"] = portrait(-24, .53)
        report = self.engine.run(b"front", ["1"])
        self.vision.studio.turns.assert_called_once_with(b"crop", preserve_front=True, turn_degrees=24.)
        self.assertEqual(report["face"]["angles"], [0, -8, 22])
        self.assertFalse(report["results"][0]["passed"])
        self.engine.product.assert_not_called()

    def test_retry_skipped_when_already_over_half_budget(self):
        def slow_turns(*args):
            self.clock.return_value = 2.5
            return [portrait(0), portrait(-13), portrait(22)], b"crop"

        self.vision.portraits.side_effect = slow_turns
        report = self.engine.run(b"front", ["1"])
        self.assertEqual(report["face"]["angles"], [0, -13, 22])
        self.vision.studio.turns.assert_not_called()
        self.assertTrue(report["results"][0]["passed"])
