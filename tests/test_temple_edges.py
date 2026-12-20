"""CPU regressions for photographed temple material and white studio edges."""
import unittest

import cv2 as cv
import numpy as np

from tryon.catalog import _temple_texture


def original(arm):
    return cv.inpaint(arm, (arm.min(2)>238).astype(np.uint8), 2, cv.INPAINT_NS)


class TempleEdgeTests(unittest.TestCase):
    def test_both_frayed_edges_and_taper_preserve_enclosed_insignia(self):
        arm = np.full((22,236,3), (47,52,58), np.uint8)
        arm[0,::2] = 208
        arm[-1,::3] = 193
        arm[12:,:58] = 255
        arm[12,:58:2] = 214
        arm[5:10,170:200] = 222
        arm[7:9,179:191] = 51
        arm[4:8,81:83] = (44,112,147)
        old = original(arm)
        clean = _temple_texture(arm)
        self.assertGreater(np.median(old[14:,:48]), 110)
        self.assertLess(clean[14:,:48].max(), 85)
        self.assertLess(clean[[0,-1]].max(), 85)
        np.testing.assert_array_equal(clean[1:11], old[1:11])
        np.testing.assert_array_equal(clean[11:-1,60:], old[11:-1,60:])
        self.assertEqual(arm[0,0,0], 208)

    def test_continuous_metal_trim_and_coloured_edges_survive(self):
        arm = np.full((18,180,3), 52, np.uint8)
        arm[0] = 205
        arm[-3] = 192
        arm[-2:] = 255
        np.testing.assert_array_equal(_temple_texture(arm), original(arm))
        arm[0,::2] = 44
        arm[0,1::2] = (156,192,220)
        np.testing.assert_array_equal(_temple_texture(arm), original(arm))

    def test_thin_and_pale_materials_keep_original_finish(self):
        for thickness, level in ((4,45), (18,160)):
            arm = np.full((thickness,180,3), level, np.uint8)
            arm[0,::2] = 220
            arm[-1,::3] = 235
            np.testing.assert_array_equal(_temple_texture(arm), original(arm))


if __name__ == "__main__":
    unittest.main()
