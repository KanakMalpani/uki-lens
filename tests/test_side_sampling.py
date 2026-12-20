"""Side hardware regressions using synthetic catalogue surfaces."""
import unittest

import cv2 as cv
import numpy as np

from tryon.render import _sample_profile
from tryon.temple import _outer_strip, orient_inscription


class SideSamplingTests(unittest.TestCase):
    def test_opposite_wire_retains_coverage_across_sampling_phases(self):
        # Seven source pixels per output pixel, thinner than one pixel of wire.
        coverage = []
        for dx in range(7):
            layer = np.zeros((60, 280, 4), np.float32)
            layer[:, 121+dx:124+dx] = [30, 44, 65, 1]
            matrix = np.diag([1/7, .5, 1])
            result = _sample_profile(layer, matrix, (40, 30), far=True)
            coverage.append(result[10, :, 3].sum())
            np.testing.assert_allclose(result[:, :, 0], 30*result[:, :, 3], atol=.001)
        self.assertGreater(min(coverage), .33)
        self.assertLess(np.ptp(coverage), .13)

    def test_overlapping_temples_keep_only_the_outer_arm(self):
        photo = np.full((320,1000,3), 255, np.uint8)
        photo[25:40] = 90
        photo[43:112] = 25
        photo[70:83, 708:780] = 197
        arm, (surface, _) = _outer_strip(photo)
        self.assertGreater(len(arm), 29)
        self.assertEqual(int(surface[:, :180].max()), 25)
        self.assertGreater(int(surface.max()), 190)

    def test_taper_does_not_pick_up_the_white_floor(self):
        photo = np.full((320,1000,3), 255, np.uint8)
        cv.fillConvexPoly(photo, np.int32([[380,117],[851,48],[851,132],[380,143]]),
                          (38,38,38))
        photo[92:101, 693:781] = 210
        _, (surface, _) = _outer_strip(photo)
        self.assertLess(int(surface[:, :200].max()), 80)
        self.assertGreater(int(surface[:, 330:390].max()), 190)
        self.assertIsNone(_outer_strip(np.full_like(photo,255)))

    def test_only_enclosed_lettering_mirrors(self):
        rgb = np.full((72,472,3), 18, np.uint8)
        rgb[:4] = 140
        for x in range(310, 404, 17):
            rgb[29:42, x:x+6] = 205
            rgb[29:33, x+6:x+10] = 205
        changed = orient_inscription(rgb)
        np.testing.assert_array_equal(changed[:, :300], rgb[:, :300])
        np.testing.assert_array_equal(changed[:20], rgb[:20])
        np.testing.assert_array_equal(changed[29:42,310:405],rgb[29:42,310:405][:,::-1])
