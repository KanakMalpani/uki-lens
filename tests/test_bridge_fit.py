"""Bridge seating regressions without any catalogue or user images."""
import unittest

import cv2 as cv
import numpy as np

from tryon.face import H, W, Portrait
from tryon.render import bridge_fit, _bridge_base, render


class BridgeFitTests(unittest.TestCase):
    def setUp(self):
        p = np.zeros((478,3), np.float32)
        p[[234,454],:2] = [[115,305],[397,305]]
        p[[127,356],:2] = [[118,282],[394,282]]
        p[[468,473],:2] = [[192,283],[320,283]]
        p[[168,6],:2] = [[256,277],[256,294]]
        p[[33,133,362,263],:2] = [[166,287],[223,287],[289,287],[346,287]]
        self.view = Portrait(np.full((H,W,3),120,np.uint8),p,0.,.85)
        self.measure = dict(width_mm=140.,scale=2.)
        alpha = self.alpha = np.zeros((240,720),np.float32)
        for x in (175,545):
            cv.rectangle(alpha,(x-158,10),(x+158,230),1,thickness=13)
        alpha[36:65,320:400] = 1
        lens = np.zeros_like(alpha)
        for x in (175,545):
            cv.rectangle(lens,(x-150,17),(x+150,223),1,thickness=-1)
        self.asset = (np.full((240,720,3),30,np.uint8),alpha,lens,None,False)

    def test_detect_lower_bar_only_and_reject_unstable_or_mislabeled_source(self):
        self.alpha[5:13,300:420] = 1
        self.assertAlmostEqual(_bridge_base(self.alpha),64.5/239)
        self.alpha[214:219,300:420] = 1
        self.assertIsNone(_bridge_base(self.alpha))
        self.alpha[214:219] = 0
        self.alpha[65:78,368] = 1
        self.assertIsNone(_bridge_base(self.alpha))
        self.alpha.fill(0)
        self.assertIsNone(_bridge_base(self.alpha))

    def test_only_high_bridges_move_and_landmarks_must_be_reliable(self):
        fit = bridge_fit(self.view,self.alpha,self.measure)
        self.assertGreater(fit["initial_gap_px"],9.)
        self.assertLess(fit["estimated_gap_px"],4.)
        self.assertLessEqual(fit["drop_fraction"],.035)
        self.alpha[65:102,320:400] = 1
        self.assertIsNone(bridge_fit(self.view,self.alpha,self.measure))
        self.alpha[65:102,320:400] = 0
        self.view.points[[168,6],:2] = 0
        self.assertIsNone(bridge_fit(self.view,self.alpha,self.measure))

    def test_deep_turn_preserves_height_and_seats_near_lens_on_both_sides(self):
        from tryon.deep import _close_enough
        self.view.points[[10,152],:2] = [[256,120],[256,440]]
        for angle in (-65,-60,60,65):
            p = self.view.points.copy()
            theta = np.deg2rad(angle)
            sign = np.sign(theta)
            p[[234,454],0] = 256 + np.array([-141,141])*np.cos(theta)
            p[[234,454],2] = np.array([-141,141])*np.sin(theta)
            p[[168,6],0] += 78*sign
            p[[468,473],0] = 256 + 56*sign + np.array([-24,24])
            view = Portrait(self.view.image,p,angle,.85)
            raw = render(view,self.asset,self.measure,self.view)
            result = render(view,self.asset,self.measure,self.view,profile=True)
            height = lambda obj: np.ptp(np.nonzero(obj.rim>.4)[0])
            self.assertGreater(height(result),height(raw)+12)
            self.assertGreater(height(result),85)
            self.assertGreater(result.hinge_overlap_px,0)
            self.assertTrue(_close_enough(view,result,self.measure,{"normalized_width_px":280.}))
            self.assertFalse(_close_enough(view,result,self.measure,{"normalized_width_px":120.}))
            result.lens[:] = 0
            self.assertFalse(_close_enough(view,result,self.measure,{"normalized_width_px":280.}))

    def test_rigid_translation_preserves_product_and_pupil_coverage_on_turns(self):
        front = self.view
        fit = bridge_fit(front,self.alpha,self.measure)
        for angle in (-24,0,24):
            points = front.points.copy()
            points[[6,168],0] += angle*.6
            points[[234,454],0] += angle*.8
            view = Portrait(front.image,points,angle,.85)
            before = render(view,self.asset,self.measure,front)
            after = render(view,self.asset,dict(self.measure,bridge_fit=fit),front)
            top_left = lambda out: np.argwhere(out.rim>.25).min(axis=0)
            dy,dx = map(int,top_left(after)-top_left(before))
            self.assertGreater(dy,0)
            self.assertLessEqual(dy,11)
            for m in ("rim","lens","texture"):
                np.testing.assert_array_equal(np.roll(getattr(before,m),(dy,dx),axis=(0,1)),getattr(after,m))
            self.assertTrue((after.lens[283,[192,320]]>.45).all())
            if angle:
                self.assertGreater(after.hinge_overlap_px,0)
