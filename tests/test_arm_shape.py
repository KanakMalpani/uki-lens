"""The visible catalogue shaft keeps its measured section along either temple."""
import unittest

import numpy as np

from tryon.arm_shape import shape_arm
from tryon.temple import OuterAccent


class ArmShapeTests(unittest.TestCase):
    def project(self, sign, taper, recession=0):
        rgb = np.zeros((40,472,3), np.uint8)
        rgb[:,350:358] = 240
        alpha = np.ones(rgb.shape[:2], np.float32)
        detail = OuterAccent(rgb, alpha, taper, True)
        mask = np.zeros((90,261), np.uint8)
        hinge = np.array([130-100*sign, 45])
        ear = np.array([130+100*sign, 45])
        arm, adjusted = shape_arm(mask, hinge, ear, np.array([0,20]), detail, recession)
        np.testing.assert_array_equal(detail.taper, taper)
        self.assertEqual(arm.shape, (20,236,3))
        self.assertEqual(np.argmax(arm[10,:,0]), 175)
        self.assertTrue(np.all(mask[45,31:230]>230))
        return mask[:,::sign], adjusted

    def test_shaft_preserves_non_linear_taper_and_logo_position_on_both_turns(self):
        taper = np.interp(np.arange(472), [0,110,235,350,471], [.3,.4,.85,1,1]).astype('f')
        for sign in (-1,1):
            mask, _ = self.project(sign, taper)
            widths = mask.sum(axis=0)/255
            for u in (.1,.25,.5,.75,.95):
                self.assertAlmostEqual(widths[round(230-200*u)], 20*taper[round(u*471)], delta=1)

    def test_recession_reduces_only_the_distal_width_and_keeps_hinge(self):
        taper = np.ones(472, np.float32)
        _, adjusted = self.project(1,taper,.12)
        self.assertAlmostEqual(adjusted.taper[-1],1.)
        self.assertAlmostEqual(adjusted.taper[0],1/1.12,places=6)

    def test_width_outliers_cannot_detach_the_shaft_or_widen_the_hinge(self):
        taper = np.linspace(0,3,472,dtype=np.float32)
        _, adjusted = self.project(1,taper)
        self.assertGreater(adjusted.taper.min(),.2)
        self.assertLessEqual(adjusted.taper.max(),1.)
