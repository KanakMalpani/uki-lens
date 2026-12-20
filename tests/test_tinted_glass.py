"""CPU checks for transmitting a portrait through catalogue sunglasses."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from tryon.face import H, W, Portrait
from tryon.render import _tinted_glass, render


class TintedGlassTests(unittest.TestCase):
    def test_transmission_keeps_gradient_hue_and_a_reflection_in_shadow(self):
        glass = np.repeat(np.uint8([[[40, 60, 80]], [[120, 140, 160]]]), 4, axis=1)
        face = np.broadcast_to(np.float32([0, 45, 130, 255])[None, :, None], glass.shape).copy()
        original = .22*face + .78*glass
        result = _tinted_glass(face, glass, np.ones(glass.shape[:2], np.float32))
        self.assertTrue((result[1] > result[0]).all())
        self.assertTrue((result[:, 2]-result[:, 1] > original[:, 2]-original[:, 1]).all())
        self.assertTrue((result[:, 0] >= .39*original[:, 0]).all())
        np.testing.assert_allclose(result[:, 3], original[:, 3], atol=.001)
        gain = (result-.22*face)/glass
        self.assertLess(np.ptp(gain, axis=2).max(), .0001)
        for mask in (None, np.zeros(glass.shape[:2], np.float32)):
            np.testing.assert_allclose(_tinted_glass(face, glass, mask), original, atol=.001)

    def test_only_tinted_lenses_over_the_face_change_in_each_view(self):
        p = np.zeros((478, 3))
        p[[234, 454], :2] = [[120, 300], [392, 300]]
        p[[127, 356], :2] = [[120, 270], [392, 270]]
        p[[468, 473], :2] = [[198, 280], [314, 280]]
        alpha = np.zeros((240, 720), np.float32)
        cv.rectangle(alpha, (16, 6), (702, 232), 1, 9)
        lens = np.zeros_like(alpha)
        lens[7:232, 17:702] = 1
        glass = np.full((*alpha.shape, 3), (90, 110, 130), np.uint8)
        image = np.full((H, W, 3), 95, np.uint8)
        skin = np.zeros((H, W), np.float32)
        skin[:, 160:350] = 1
        for angle in (-24, 0, 24):
            view = Portrait(image, p, angle, 1, None, skin)
            for tinted in (True, False):
                args = view, (glass, alpha, lens, None, tinted), dict(width_mm=140, scale=1.85), view
                with patch("tryon.render._tinted_glass", lambda rgb, g, s: .22*rgb+.78*g):
                    old = render(*args)
                new = render(*args)
                for attr in ("texture", "lens", "rim", "support"):
                    np.testing.assert_array_equal(getattr(old, attr), getattr(new, attr))
                delta = cv.absdiff(old.image, new.image).max(axis=2)
                self.assertFalse(delta[(new.lens == 0) | (new.rim == 1)].any())
                self.assertLessEqual(delta[skin == 0].max(), 1)
                self.assertEqual(bool(delta.any()), tinted)
