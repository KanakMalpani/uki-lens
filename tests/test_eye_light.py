"""CPU-only shadow correction tests with synthetic open eyes."""
import unittest

import cv2 as cv
import numpy as np

from tryon.eye_light import _EYES, enhance_eyes


class EyeLightTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((112, 200, 3), (23, 43, 62), np.uint8)
        self.points = np.zeros((478, 3), np.float32)
        self.outside = np.ones(self.image.shape[:2], np.uint8)
        angle = np.arange(16)*np.pi/8
        for (iris, ids), x in zip(_EYES, (50, 150)):
            self.points[iris, :2] = x, 56
            contour = np.rint(np.c_[x-20*np.cos(angle), 56-8*np.sin(angle)]).astype(np.int32)
            self.points[ids, :2] = contour
            cv.fillPoly(self.outside, [contour], 0)
            cv.polylines(self.outside, [contour], True, 1)
            self.image[53:60, x-12:x+13] = np.arange(25)[:, None] + [10, 15, 20]
            self.image[56, x-2:x+2] = [[0]*3, [6]*3, [255]*3, [170]*3]

    def test_bounded_lift_preserves_contours_texture_hue_and_endpoints(self):
        before = self.image.copy()
        shown = enhance_eyes(self.image, self.points, {})
        np.testing.assert_array_equal(self.image, before)
        self.assertEqual(shown.dtype, np.uint8)
        delta = shown.astype(int) - before
        self.assertGreaterEqual(delta.min(), 0)
        self.assertLessEqual(delta.max(), 16)
        self.assertFalse(delta[self.outside > 0].any())
        for x in (50, 150):
            self.assertFalse(delta[56, x-2:x+2].any())
            strip = np.s_[55, x-6:x+7]
            self.assertTrue((delta[strip] > 0).all())
            self.assertTrue((np.diff(shown[strip].astype(int), axis=0) > 0).all())
            # Channels track one common gain to within rounding.
            ratio = shown[strip].sum(axis=1) / before[strip].sum(axis=1)
            np.testing.assert_allclose(shown[strip], before[strip]*ratio[:, None], atol=1)

    def test_each_eye_is_metered_independently(self):
        self.image[:, 100:] = np.maximum(self.image[:, 100:], 140)
        shown = enhance_eyes(self.image, self.points, dict(luminance=155))
        self.assertTrue(np.any(shown[:, :100] > self.image[:, :100]))
        np.testing.assert_array_equal(shown[:, 100:], self.image[:, 100:])

    def test_unreliable_or_closed_eyes_do_nothing(self):
        for invalid in (None, self.points[:468], np.zeros_like(self.points)):
            self.assertIs(enhance_eyes(self.image, invalid, {}), self.image)
        self.points[159, 1] = np.nan
        self.points[473, 1] = 86
        self.assertIs(enhance_eyes(self.image, self.points, {}), self.image)
        self.points[:, 1] = 56
        self.assertIs(enhance_eyes(self.image, self.points, {}), self.image)

    def test_no_amplification_of_repaired_or_flat_regions(self):
        info = dict(frame_recovery=dict(pixels=500))
        self.assertIs(enhance_eyes(self.image, self.points, info), self.image)
        self.image[:] = 32
        self.assertIs(enhance_eyes(self.image, self.points, {}), self.image)
