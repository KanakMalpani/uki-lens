"""Synthetic deep turns with a sideburn, a visible helix and a hidden ear."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from tryon.face import H, W, Portrait, yaw
from tryon.render import _ear_root, render


class ProfileEarTests(unittest.TestCase):
    def fixture(self, side):
        p = np.zeros((478,3),np.float32)
        p[[234,454],0] = [176,336]
        p[454,2] = -side*np.sqrt(300**2-160**2)
        p[[10,152],1] = [100,500]
        p[[127,356],:2] = [[108,310],[404,310]]
        p[[468,473],0] = [226-80*side,286-80*side]
        p[[168,6],0] = 256-80*side
        p[[468,473,168,6],1] = 290
        image = np.full((H,W,3),180,np.uint8)
        skin = np.zeros((H,W),np.float32)
        # A distinct proximal hairline has more support than the helix
        # within a search limited to 35% of the foreshortened cheek span.
        x = 256+side*148
        cv.rectangle(skin,(x,310),(x+side*27,390),1,-1)
        cv.ellipse(skin,(x+side*64,340),(23,42),0,0,360,1,-1)
        self.view = Portrait(image,p,yaw(p),1,np.zeros_like(skin),skin)
        fp = p.copy()
        fp[[234,454],0] = [106,406]
        fp[454,2] = 0
        fp[[468,473,168,6],0] += 80*side
        self.front = Portrait(image,fp,0,1)
        alpha = np.zeros((240,720),np.float32)
        cv.rectangle(alpha,(19,5),(700,234),1,8)
        self.asset = (np.zeros((*alpha.shape,3),np.uint8),alpha,np.zeros_like(alpha),None,False)

    def project(self, length=None, profile=True):
        measure = dict(width_mm=140,scale=2,temple_length_mm=length)
        return render(self.view,self.asset,measure,self.front,profile=profile)

    def test_helix_beyond_sideburn_on_both_turns(self):
        for side in (-1,1):
            with self.subTest(side=side):
                self.fixture(side)
                target = _ear_root(self.view,np.eye(2),side,profile=True)
                self.assertIsNotNone(target)
                self.assertGreater(side*(target[0]-256),188)
                self.assertLess(target[1],306)
                result = self.project(145)
                self.assertEqual(result.ear_contact,"ear")
                self.assertLessEqual(result.ear_gap_px,2)
                self.assertGreater(result.hinge_overlap_px,0)
                np.testing.assert_array_equal(result.image,self.project().image)

    def test_arm_cannot_reappear_beyond_a_narrow_helix(self):
        for side in (-1,1):
            self.fixture(side)
            root = 256+side*195
            self.asset = (*self.asset[:3],np.zeros((40,236,3),np.uint8),False)
            self.view.skin.fill(0)
            self.view.skin[:,root+side*np.arange(1,6)] = 1.
            with patch("tryon.render._ear_root",return_value=np.float32([root,290])):
                narrow = self.project(145)
                self.view.skin[:,root+side*np.arange(6,20)] = 1.
                wide = self.project(145)
            self.assertEqual(narrow.ear_contact,"ear")
            self.assertLessEqual(narrow.ear_gap_px,2)
            self.assertGreater(narrow.hinge_overlap_px,0)
            self.assertEqual(narrow.hinge_overlap_px,wide.hinge_overlap_px)
            self.assertEqual(narrow.arm_px,wide.arm_px)
            self.assertGreater(narrow.image[290,root+side*6].min(),165)

    def test_short_temple_does_not_stretch_to_claim_contact_or_move_rim(self):
        for side in (-1,1):
            self.fixture(side)
            short, full = self.project(70), self.project(145)
            self.assertEqual(short.ear_contact,"estimated")
            self.assertIsNone(short.ear_gap_px)
            self.assertGreater(short.hinge_overlap_px,0)
            self.assertLess(short.arm_px,full.arm_px)
            np.testing.assert_array_equal(short.rim,full.rim)
            np.testing.assert_array_equal(self.project(70,False).image,self.project(145,False).image)

    def test_unknown_ear_stays_hidden_behind_foreground_hair(self):
        for side in (-1,1):
            self.fixture(side)
            self.view.skin.fill(0)
            self.view.hair[:,side*(np.arange(W)-256)>65] = 1
            result = self.project(145)
            self.assertEqual(result.ear_contact,"hair")
            self.assertIsNone(result.ear_gap_px)
            self.assertFalse(result.support[:,256+side*140].any())
