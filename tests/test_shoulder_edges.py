import unittest

import cv2 as cv
import numpy as np

from tryon.face import H, W, complete_shirt_edges


class ShirtEdgeTests(unittest.TestCase):
    def setUp(self):
        matte = np.zeros((H, W), np.float32)
        matte[480:, 48:-92] = 1
        self.alpha = cv.GaussianBlur(matte, (0, 0), 1.5)
        self.cloth = self.alpha.copy()
        self.dark = 52 - 23*matte
        self.hair = np.zeros_like(matte)
        self.skin = np.zeros_like(matte)

    def run_fill(self):
        complete_shirt_edges(self.alpha, self.cloth, self.dark, self.hair, self.skin)

    def test_vertical_cuts_extend_outward_with_a_soft_sloping_top(self):
        self.run_fill()
        for x in (0, W-1):
            self.assertEqual(self.alpha[-1, x], 1)
            self.assertEqual(self.cloth[-1, x], 1)
            self.assertTrue(24 < self.dark[-1, x] <= 29)
            self.assertEqual(self.alpha[490, x], 0)
            self.assertTrue(np.any((self.alpha[:, x] > 0) & (self.alpha[:, x] < 1)))
        self.assertLess(np.argmax(self.alpha[:, 0] > .5), np.argmax(self.alpha[:, -1] > .5))

    def test_skin_hair_and_solid_fabric_are_unchanged(self):
        self.skin[580:, 17:36] = .9
        self.hair[565:, -74:-59] = .8
        keep = (self.skin+self.hair > 0) | (self.alpha == 1)
        arrays = self.alpha, self.cloth, self.dark
        before = [a[keep] for a in arrays]
        self.run_fill()
        for a, original in zip(arrays, before):
            np.testing.assert_array_equal(a[keep], original)

    def test_background_uncertainty_does_not_leave_a_white_seam(self):
        self.skin.fill(.05)
        self.skin[:, 47:49] = .27
        self.run_fill()
        self.assertTrue(np.all(self.alpha[-10:, :50] == 1))
        self.assertTrue(np.all(self.cloth[-10:, :50] == 1))
        self.assertLess(self.dark[-10:, :50].max(), 32)

    def test_sloped_sleeves_and_missing_fabric_are_unchanged(self):
        for i in range(60):
            self.alpha[-1-i, :48+i] = 0
        self.cloth[:, -150:] = 0
        before = self.alpha.copy()
        self.run_fill()
        np.testing.assert_array_equal(self.alpha, before)
