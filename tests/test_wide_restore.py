import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch

from eval.wide_compare import passes
from eval.wide_pairs import bucket
from eval.wide_restore import restore
from tryon.face import Portrait


class WideAngleTests(unittest.TestCase):
    def test_both_directions_and_shallow_angles(self):
        for sign in (-1, 1):
            self.assertEqual(bucket(sign*10), "front")
            for angle in (55, 60, 65):
                self.assertEqual(bucket(sign*angle), "side")
            for angle in (10.01, 54.99, 65.01, float("nan")):
                self.assertIsNone(bucket(sign*angle))

    def test_landmark_and_identity_limits(self):
        first = dict(identity=.74, yaw=-57., eye=.01, jaw=.02, expression=.025, gaze=.05)
        self.assertTrue(passes(first, dict(first, expression=.026, identity=.732)))
        for changes in (dict(eye=None), dict(jaw=float("nan")), dict(yaw=-54.5),
                        dict(identity=.730), dict(expression=.0263), dict(gaze=float("inf"))):
            self.assertFalse(passes(first, dict(first, **changes)), changes)
        self.assertFalse(passes(dict(first, identity=.481), dict(first, identity=.479)))
        self.assertFalse(passes(dict(first, gaze=float("inf")), first))

    def setUp(self):
        x = np.arange(160)
        tone = np.rint(100 + 50*np.cos(x*.32)).astype(np.uint8)
        pixels = np.tile(tone[None, :, None], (160, 1, 3)) + np.uint8([0, 25, 55])
        points = np.tile([[15., 15.], [144., 15.], [144., 144.], [15., 144.]], (120, 1))
        skin = np.ones((160, 160), np.float32)
        hair = np.zeros_like(skin)
        hair[:40] = 1
        skin[116:] = 0
        self.view = Portrait(pixels, points, -57, .74, hair, skin)

    def test_only_face_luminance_can_change(self):
        view = self.view
        pixels = view.image.copy()
        with patch("eval.wide_restore.predict", side_effect=lambda net, x: (x-.49)*10):
            new = restore(torch.nn.Conv2d(1, 1, 1), view)
        delta = new.image.astype(int) - pixels
        self.assertTrue(delta.any())
        self.assertLessEqual(np.abs(delta).max(), 17)
        self.assertFalse(delta[:40].any() or delta[116:].any() or delta[:, :15].any())
        self.assertFalse(np.diff(delta, axis=2).any())
        np.testing.assert_array_equal(pixels, view.image)
        self.assertIs(new.points, view.points)
        self.assertEqual(new.angle, view.angle)

    def test_no_guess_when_masks_or_landmarks_are_missing(self):
        for view in (replace(self.view, skin=None), replace(self.view, hair=None),
                     replace(self.view, points=self.view.points[:10]),
                     replace(self.view, points=self.view.points * np.nan)):
            self.assertIs(restore(None, view), view)
        with self.assertRaises(ValueError):
            restore(None, self.view, amount=2.)
