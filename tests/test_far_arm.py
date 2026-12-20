"""CPU-only checks for the short return behind the far lens."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from tryon.face import H, W, Portrait
from tryon.render import render


class FarArmTests(unittest.TestCase):
    def scene(self, side, tinted=False, temple=True):
        p = np.zeros((478,3))
        p[[234,454],:2] = [[140,300],[372,300]]
        p[[127,356],:2] = [[140,270],[372,270]]
        p[[468,473],:2] = [[198+side*30,260],[314+side*30,260]]
        image = np.full((H,W,3),255,np.uint8)
        skin = np.zeros((H,W),np.float32)
        skin[:,140:373] = 1
        image[skin>0] = 95
        view = Portrait(image,p,side*24,1,np.zeros_like(skin),skin)
        alpha = np.zeros((240,720),np.float32)
        cv.rectangle(alpha,(18,6),(701,232),1,10)
        lens = np.zeros_like(alpha)
        lens[7:232,19:701] = 1
        photo = np.full((*alpha.shape,3),45,np.uint8)
        arm = np.full((10,180,3),(24,86,120),np.uint8) if temple else None
        return view,(photo,alpha,lens,arm,tinted),dict(width_mm=140,scale=1.85),view

    def difference(self, scene):
        view = scene[0]
        source = view.image.copy()
        with patch("tryon.render._far_arm",return_value=None):
            before = render(*scene)
        after = render(*scene)
        np.testing.assert_array_equal(source,view.image)
        np.testing.assert_array_equal(before.rim,after.rim)
        np.testing.assert_array_equal(before.texture,after.texture)
        self.assertEqual(before.arm_px,after.arm_px)
        changes = cv.absdiff(before.image,after.image).max(axis=2)
        self.assertFalse(changes[~after.support].any())
        self.assertFalse(changes[after.rim>=.9999].any())
        self.assertFalse(changes[view.skin+view.hair>0].any())
        return changes

    def test_returns_reach_both_silhouettes_behind_glass(self):
        for side in (-1,1):
            for temple in (True,False):
                clear = self.difference(self.scene(side,temple=temple))
                tint = self.difference(self.scene(side,tinted=True,temple=temple))
                self.assertGreater(clear[:,256+side*117].max(),65)
                self.assertGreater(tint.max(),10)
                self.assertLess(tint.max(),.35*clear.max())

    def test_pale_hair_occludes_return_without_reappearance(self):
        for side in (-1,1):
            scene = self.scene(side)
            distance = side*(np.arange(W)-256)
            scene[0].hair[:,(distance>=126)&(distance<=129)] = 1
            changes = self.difference(scene)
            self.assertGreater(changes[:,distance>129].max(),65)
            self.assertFalse(changes[:,distance<126].any())

    def test_omit_if_hidden_or_no_confirmed_head_edge(self):
        scene = self.scene(1)
        scene[0].hair.fill(1)
        self.assertFalse(self.difference(scene).any())
        scene[0].hair.fill(0)
        scene[0].skin.fill(0)
        scene[0].image.fill(255)
        self.assertFalse(self.difference(scene).any())
