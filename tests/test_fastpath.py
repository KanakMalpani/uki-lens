"""Pixel parity and request-local segmentation reuse, without loading models."""
import threading
from concurrent.futures import ThreadPoolExecutor, wait
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from tryon.face import H, W, Reject, Vision, FrontAnalysis


def segmentation(arrays):
    return SimpleNamespace(confidence_masks=[
        SimpleNamespace(numpy_view=lambda array=array: array) for array in arrays
    ])


def original_blend(image, masks):
    bg, hair, face, body, clothes, _ = masks
    _, labels = cv.connectedComponents((bg < .80).astype(np.uint8))
    person = labels[H//2, H//2]
    alpha = cv.GaussianBlur(np.clip((.85-bg)/.68, 0, 1)*(labels == person), (0, 0), 1.5)[:, :, None]
    cloth = cv.GaussianBlur(np.clip((clothes-.12)/.68, 0, 1), (0, 0), 2)[:, :, None]
    grey = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    dark = (19 + grey[:, :, None]*.15)*np.float32([1.09, 1.02, 1])
    rgb = image*(1-cloth)+dark*cloth
    out = np.clip(rgb*alpha+255*(1-alpha), 0, 255).astype(np.uint8)
    crop = slice((H-W)//2, (H+W)//2)
    return out[:, crop], hair[:, crop], (face+body)[:, crop]


class FastPathTests(unittest.TestCase):
    def setUp(self):
        self.vision = Vision.__new__(Vision)
        self.vision.segment = Mock()
        rng = np.random.default_rng(115)
        self.image = rng.integers(0, 256, (H, H, 3), np.uint8)
        self.masks = rng.random((6, H, H), np.float32)
        self.masks[0, H//2, H//2] = 0
        self.masks[5].fill(0)
        self.analysis = segmentation(self.masks)
        self.vision.segment.segment.return_value = self.analysis

    def test_pixels_and_occlusion_match_full_size_blend(self):
        # A disconnected region and a contour crossing the final crop edge.
        self.masks[0, :, 88:93] = 1
        self.masks[0, 100:400, 550:578] = 1
        for cloth in (None, 0, 1):
            with self.subTest(cloth=cloth):
                if cloth is not None:
                    self.masks[4].fill(cloth)
                expected = original_blend(self.image, self.masks)
                actual = self.vision.finish(self.image)
                for a, b in zip(actual, expected):
                    self.assertEqual(a.dtype, b.dtype)
                    np.testing.assert_array_equal(a, b)
                    self.assertFalse(np.shares_memory(a, self.masks))

    def test_reused_masks_still_require_a_foreground_subject(self):
        self.masks[0].fill(1)
        with self.assertRaises(Reject):
            self.vision.finish(self.image, front_masks=FrontAnalysis(self.image,self.analysis.confidence_masks))
        self.vision.segment.segment.assert_not_called()

    def prepare_vision(self):
        points = np.zeros((478, 3), np.float32)
        points[[234, 454], 0] = (193, 447)
        points[[10, 152], 1] = (150, 478)
        points[[468, 473, 33, 263], :2] = [(270, 284), (370, 284), (230, 284), (410, 284)]
        self.vision.detector = Mock()
        self.vision.detector.process.return_value.detections = [object()]
        self.vision._locate = Mock(side_effect=lambda *_: (points.copy(), 240))
        self.vision.landmarks = Mock(side_effect=lambda *_: points.copy())
        self.vision.feature = Mock(return_value=np.ones(1, np.float32))
        self.vision.studio = Mock()
        self.vision._side_segment = None
        self.side = Mock()
        self.side.segment.return_value = self.analysis
        self.vision._new_segmenter = Mock(return_value=self.side)

    def test_only_an_unchanged_front_avoids_repeat_segmentation(self):
        self.prepare_vision()
        self.assertEqual(len(self.vision.prepare(self.image, allow_turn=True)), 4)
        base, p, ref, info, masks = self.vision.prepare(self.image, allow_turn=True, return_masks=True)
        self.assertNotIn("masks", info)
        for front, calls in [(base, 1), (base.copy(), 2)]:
            with self.subTest(reused=front is base):
                self.vision.segment.segment.reset_mock()
                self.side.segment.reset_mock()
                self.vision.studio.turns.return_value = [front, base.copy(), base.copy()]
                views, _ = self.vision.portraits(base, p, ref, front_masks=masks)
                self.assertEqual(self.vision.segment.segment.call_count, calls)
                self.side.segment.assert_called_once()
                np.testing.assert_array_equal(views[0].image, original_blend(front, self.masks)[0])
        self.vision._new_segmenter.assert_called_once()

    def test_parallel_sides_match_serial_and_keep_landmarks_on_the_caller(self):
        self.prepare_vision()
        base, p, ref, _, masks = self.vision.prepare(self.image, allow_turn=True, return_masks=True)
        self.vision.studio.turns.return_value = [base, 255-base, np.flip(base, axis=1).copy()]
        serial, _ = self.vision.portraits(base, p, ref)
        self.vision._new_segmenter.assert_not_called()
        caller = threading.current_thread()
        workers = []
        barrier = threading.Barrier(2, timeout=5)

        def main_segment(_):
            self.assertIs(threading.current_thread(), caller)
            barrier.wait()
            return self.analysis

        def side_segment(_):
            workers.append(threading.current_thread())
            barrier.wait()
            return self.analysis

        detect = self.vision.landmarks.side_effect

        def landmarks(image):
            self.assertIs(threading.current_thread(), caller)
            return detect(image)

        self.vision.segment.segment.side_effect = main_segment
        self.side.segment.side_effect = side_segment
        self.vision.landmarks.side_effect = landmarks
        parallel, _ = self.vision.portraits(base, p, ref, front_masks=masks)
        self.assertEqual(len(workers), 1)
        self.assertFalse(workers[0].is_alive())
        self.assertEqual(self.vision.landmarks.call_count, 6)
        for a, b in zip(serial, parallel, strict=True):
            for field in ("image", "hair", "skin", "points"):
                np.testing.assert_array_equal(getattr(a, field), getattr(b, field))

    def test_parallel_rejections_join_the_worker_and_propagate(self):
        self.prepare_vision()
        base, p, ref, _, masks = self.vision.prepare(self.image, allow_turn=True, return_masks=True)
        self.vision.studio.turns.return_value = [base, base.copy(), base.copy()]
        for failure in ("main", "side"):
            with self.subTest(failure=failure):
                workers = []

                def worker(_):
                    workers.append(threading.current_thread())
                    if failure == "side":
                        raise Reject("side")
                    return self.analysis

                self.side.segment.side_effect = worker
                self.vision.segment.segment.side_effect = Reject("main") if failure == "main" else None
                with self.assertRaisesRegex(Reject, failure):
                    self.vision.portraits(base, p, ref, front_masks=masks)
                self.assertEqual(len(workers), 1)
                self.assertFalse(workers[0].is_alive())

    def test_cuda_worker_measures_second_portrait_and_recovery(self):
        self.prepare_vision()
        v = self.vision
        v.studio.device = "cuda"
        base, p, ref, _, masks = v.prepare(self.image, allow_turn=True, return_masks=True)
        v.studio.turns.return_value = [base, 255-base, base.copy()]
        v.mesh, v.recognizer, v._side_mesh = Mock(), Mock(), None
        v._new_mesh = Mock()
        v._readers = [Mock(), Mock()]
        for reader in v._readers:
            reader.feature.return_value = ref
        side = v.profile_readers()[1]
        v.profile_readers = Mock(return_value=(v, side))
        serial, _ = v.portraits(base, p, ref)
        caller = threading.current_thread()
        barrier = threading.Barrier(2, timeout=5)

        def measure(image):
            self.assertIsNot(threading.current_thread(), caller)
            barrier.wait()
            return v.landmarks.side_effect(image)

        def segment(image):
            self.assertIs(threading.current_thread(), caller)
            barrier.wait()
            return self.analysis

        side.landmarks = Mock(side_effect=measure)
        side.feature = Mock(return_value=ref)
        v.segment.segment.side_effect = segment
        with ThreadPoolExecutor(1) as pool:
            views, _ = v.portraits(base, p, ref, front_masks=masks, workers=pool)
            for a, b in zip(serial, views, strict=True):
                for field in ("image", "hair", "skin", "points", "identity"):
                    np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
            side.feature.assert_not_called()
            v.recover_turn(base, views, ref, workers=pool)
        self.assertEqual(side.landmarks.call_count, 2)
        self.assertEqual(self.side.segment.call_count, 2)
        side.feature.assert_called_once()

    def test_cuda_rejection_joins_side_before_return(self):
        self.prepare_vision()
        v = self.vision
        side = Mock()
        v.profile_readers = Mock(return_value=(v, side))
        v.portrait = Mock(side_effect=Reject("main"))
        with ThreadPoolExecutor(1) as pool, patch("tryon.face.wait", wraps=wait) as join:
            with self.assertRaisesRegex(Reject, "main"):
                v._parallel_portraits([self.image]*2, None, pool)
            join.assert_called_once()
            self.assertTrue(join.call_args.args[0][0].done())
            v.portrait.side_effect = None
            side.portrait.side_effect = Reject("side")
            with self.assertRaisesRegex(Reject, "side"):
                v._parallel_portraits([self.image]*3, None, pool)

    def test_provisional_turns_reuse_only_the_validated_input(self):
        self.prepare_vision()
        self.vision.studio.device = "cuda"
        self.vision.studio.turns.side_effect = lambda im, **kw: [im, im.copy(), im.copy()]
        with ThreadPoolExecutor(1) as pool:
            base,p,ref,_,masks = self.vision.prepare(self.image,allow_turn=True,return_masks=True,workers=pool)
        self.assertIs(masks.turns[0],base)
        self.vision.portraits(base,p,ref,front_masks=masks)
        self.vision.studio.turns.assert_called_once()
        self.vision.portraits(base.copy(),p,ref,front_masks=masks)
        self.assertEqual(self.vision.studio.turns.call_count,2)

    def test_removed_frame_uses_the_clean_recheck(self):
        self.prepare_vision()
        original = self.masks.copy()
        original[5].fill(1)
        original[1].fill(0)
        self.vision.segment.segment.side_effect = [segmentation(original), self.analysis]
        self.vision.cleaner = Mock()
        self.vision.cleaner.apply.return_value = self.image.copy()
        self.vision.studio.device = "cuda"
        self.vision.studio.turns.side_effect = lambda im, **kw: [im, im.copy(), im.copy()]
        with patch("tryon.face.frame_mask", return_value=np.ones((H, H), np.uint8)), ThreadPoolExecutor(1) as pool:
            base, _, _, info, masks = self.vision.prepare(self.image, allow_turn=True, return_masks=True, workers=pool)
        self.vision.studio.turns.assert_called_once()
        self.assertIs(self.vision.studio.turns.call_args.args[0], self.vision.cleaner.apply.return_value)
        self.assertIs(masks.turns[0],base)
        self.assertIn("frame_recovery", info)
        _, hair, _ = self.vision.finish(base, front_masks=masks)
        np.testing.assert_array_equal(hair, self.masks[1, :, (H-W)//2:(H+W)//2])
        self.assertEqual(self.vision.segment.segment.call_count, 2)
