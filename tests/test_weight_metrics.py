"""Exercise visible-pixel diagnostics without loading model weights."""
import unittest
from unittest.mock import Mock, call

import cv2 as cv
import numpy as np

from eval.weight_metrics import measure, texture
from tests.test_jaw import portrait as jaw_fixture
from tests.test_profile_likeness import portrait as eye_fixture
from tryon.face import Portrait, Reject


def mesh():
    p = eye_fixture().points
    p[454, 0] = 100
    p[[468, 473], :2] = [[140, 210], [260, 216]]
    return p


class WeightMetricsTests(unittest.TestCase):
    def score(self, source, turned):
        front = Portrait(object(), None, 0., None)
        side = Portrait(object(), None, -20., .1)
        reader = Mock()
        reader.landmarks.side_effect = [source, turned]
        reader.feature.return_value = np.array([.8, .6], np.float32)
        scores = measure(reader, np.array([1., 0.]), front, side)
        self.assertEqual(reader.landmarks.call_args_list, [call(front.image), call(side.image)])
        if scores["identity"] is not None:
            reader.feature.assert_called_once_with(side.image, turned)
        self.assertIsNone(side.points)
        self.assertEqual(side.angle, -20.)
        self.assertTrue(all(v is None or type(v) is float for v in scores.values()))
        return scores

    def test_fresh_angle_selects_near_eye_and_preserves_signed_gaze(self):
        for sign, iris in [(1, 468), (-1, 473)]:
            turned = mesh()
            turned[454, 2] = sign * 100
            turned[iris, 0] += 5
            scores = self.score(mesh(), turned)
            self.assertAlmostEqual(scores["identity"], .8)
            self.assertAlmostEqual(scores["yaw"], sign * 45)
            self.assertAlmostEqual(scores["gaze"], sign * .1)
            for name in ("eye", "lid", "shape"):
                self.assertEqual(scores[name], 0.)
            self.assertIsNone(scores["jaw"])
            self.assertIsNone(scores["expression"])

    def test_valid_jaw_and_expression_zero_and_drift(self):
        p = jaw_fixture().points
        p[454, 0] = 100
        p[[82, 81], 1] = 72
        p[[87, 178], 1] = 75
        p[[61, 78, 95], :2] = [10, 72]
        turned = p.copy()
        turned[454, 2] = 100
        scores = self.score(p, turned)
        self.assertEqual(scores["jaw"], 0.)
        self.assertEqual(scores["expression"], 0.)
        self.assertIsNone(scores["lid"])
        turned[[13, 14, 17], 1] += 2
        turned[[61, 78, 95], 1] += 3
        scores = self.score(p, turned)
        self.assertGreater(scores["jaw"], 0.)
        self.assertGreater(scores["expression"], 0.)

    def test_missing_detections_and_iris_are_not_perfect_scores(self):
        self.assertTrue(all(v is None for v in self.score(mesh(), Reject()).values()))
        turned = mesh()
        turned[454, 2] = 100
        scores = self.score(Reject(), turned)
        self.assertEqual(scores["yaw"], 45.)
        self.assertIsNone(scores["shape"])
        scores = self.score(mesh(), turned[:468])
        for name in ("identity", "eye", "gaze"):
            self.assertIsNone(scores[name])
        self.assertEqual(scores["lid"], 0.)


class TextureTests(unittest.TestCase):
    def setUp(self):
        self.reader = Mock()
        points = mesh()
        points[454, 2] = 100
        points[[172, 61, 205], :2] = [[115, 340], [180, 310], [150, 270]]
        self.reader.landmarks.return_value = points
        image = np.random.default_rng(12).integers(80, 180, (440, 360, 3), np.uint8)
        skin = np.zeros(image.shape[:2], np.float32)
        skin[100:400, 115:220] = 1
        self.view = Portrait(image, None, -40., None, skin=skin)

    def test_blur_reduces_each_visible_region_and_background_is_ignored(self):
        original = texture(self.reader, self.view)
        self.assertEqual(set(original), {"eye_detail", "jaw_detail", "skin_detail"})
        self.view.image[self.view.skin == 0] = 0
        self.assertEqual(texture(self.reader, self.view), original)
        self.view.image = cv.GaussianBlur(self.view.image, (0, 0), 2)
        blurred = texture(self.reader, self.view)
        for key, value in original.items():
            self.assertIs(type(value), float)
            self.assertLess(blurred[key], value * .5)
        self.reader.feature.assert_not_called()

    def test_unsupported_regions_are_missing(self):
        self.view.hair = np.ones_like(self.view.skin)
        self.assertTrue(all(v is None for v in texture(self.reader, self.view).values()))
        self.reader.landmarks.side_effect = Reject()
        self.assertTrue(all(v is None for v in texture(self.reader, self.view).values()))

    def test_opposite_turn_uses_mirrored_landmarks_and_preserves_contrast(self):
        original = texture(self.reader, self.view)
        p = self.reader.landmarks.return_value
        p[454, 2] *= -1
        target = [263, 362, 397, 291, 425]
        p[target] = p[[33, 133, 172, 61, 205]]
        p[target, 0] = self.view.image.shape[1] - 1 - p[target, 0]
        self.view.image = cv.flip(self.view.image, 1)
        self.view.skin = cv.flip(self.view.skin, 1)
        mirrored = texture(self.reader, self.view)
        for key, value in original.items():
            self.assertAlmostEqual(mirrored[key], value, places=4)
