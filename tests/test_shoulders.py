"""Regression cases for a mesh chair showing through the studio matte."""
import unittest

import cv2 as cv
import numpy as np

from tryon.face import H, W, refine_shoulders


class ShoulderTests(unittest.TestCase):
    def setUp(self):
        self.bg = np.full((H, W), .92, np.float32)
        self.bg[595:] = .02
        self.hair = np.zeros_like(self.bg)
        self.skin = np.zeros_like(self.bg)

    def refine(self):
        cloth = np.clip(1-self.bg-self.hair-self.skin, 0, 1)
        before = cv.GaussianBlur(np.clip((.85-self.bg)/.68, 0, 1), (0,0), 1.5)
        after = before.copy()
        refine_shoulders(after, self.bg, cloth, self.hair, self.skin)
        return before, after

    def test_chair_clears_without_cutting_skin_hair_or_the_shirt(self):
        self.bg[540:595,390:475] = .47
        self.hair[545:576,385:400] = .4
        self.skin[565:595,462:480] = .5
        before, after = self.refine()
        self.assertGreater(before[550:580,410:450].mean(), .4)
        self.assertLess(after[550:580,410:450].max(), .01)
        self.assertTrue(np.all((after >= 0) & (after <= before)))
        keep = (self.hair+self.skin > 0) | (self.bg < .04)
        np.testing.assert_array_equal(after[keep], before[keep])
        np.testing.assert_array_equal(after[:480], before[:480])

    def test_soft_edge_and_unsupported_patches_are_unchanged(self):
        self.bg[589:595] = .42            # normal antialiased edge
        self.bg[540:,35:95] = .48        # no confident foreground below
        self.bg[480:595,385:465] = .32   # no background above
        before, after = self.refine()
        np.testing.assert_array_equal(before, after)

    def test_isolated_speck_in_chair_is_removed(self):
        self.bg[540:595,390:475] = .47
        self.bg[554:556,416:418] = .10
        before, after = self.refine()
        self.assertGreater(before[555,417],.5)
        self.assertLess(after[555,417],.01)
