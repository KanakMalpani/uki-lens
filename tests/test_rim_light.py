"""CPU tests for local separation of hardware and portrait tones."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from tryon.face import H, W, Portrait
from tryon.render import _rim_light, render


class RimLightTests(unittest.TestCase):
    def test_one_level_portrait_stripes_do_not_print_through_uniform_hardware(self):
        for level in (32,64,127,128,129,192,224):
            rim = np.ones((12,36),np.float32)
            frame = np.full((*rim.shape,3),level,np.float32)
            portrait = frame.astype(np.uint8)
            portrait[:,1::3] += 1
            portrait[:,2::3] -= 1
            _rim_light(frame,rim,portrait)
            self.assertLess(float(np.ptp(frame)),1)
            self.assertGreater(abs(float(frame.mean())-level),1)
            frame.fill(level)
            portrait.fill(level)
            portrait[:,1::2] += 1
            _rim_light(frame,rim,portrait)
            self.assertLess(float(np.ptp(frame)),1)

    def test_low_contrast_brown_rim_preserves_chroma_and_matte(self):
        rim = np.float32([[1,1,1,.5,0,1]])
        color = np.full((1,6,3),(27,35,58),np.float32)
        portrait = color.astype(np.uint8)
        portrait[0,0] += 2
        portrait[0,1] -= 2
        portrait[0,-1] = 220
        output = color.copy()
        _rim_light(output,rim,portrait)
        change = output-color
        self.assertLess(change[0,0,0],0)
        self.assertGreater(change[0,1,0],0)
        self.assertGreater(change[0,2,0],change[0,3,0])
        self.assertFalse(change[0,4:].any())
        self.assertLessEqual(abs(change).max(),8)
        np.testing.assert_allclose(np.diff(output,axis=2),np.diff(color,axis=2),atol=1e-5)

    def test_glare_rolloff_and_neighboring_reflections_preserve_rim_contrast(self):
        rim = np.ones((7,7),np.float32)
        portrait = np.full((7,7,3),25,np.uint8)
        frame = np.full((7,7,3),(54,56,60),np.float32)
        portrait[3,3] = [59,59,63]
        frame[0,0] = 254
        portrait[0,0] = 250
        _rim_light(frame,rim,portrait)
        self.assertLess(frame[3,3,0],54)
        self.assertLessEqual(np.max(frame[0,0]),244)
        self.assertGreaterEqual(np.min(frame[0,0]),242)

    def test_deep_shadow_and_glare_stay_in_gamut(self):
        img = np.float32([[[0,0,0],[255,255,255],[0,20,255]]])
        _rim_light(img,np.ones((1,3),np.float32),img.astype(np.uint8))
        self.assertTrue(np.all((0<=img)&(img<=255)))
        self.assertGreater(img[0,0,0],0)
        self.assertLess(img[0,1,0],255)
        np.testing.assert_array_equal(img[0,2],[0,20,255])

    def test_changes_are_confined_to_hardware_on_all_three_views(self):
        p = np.zeros((478,3))
        p[[234,454],:2] = [[120,300],[392,300]]
        p[[127,356],:2] = [[120,270],[392,270]]
        p[[468,473],:2] = [[198,280],[314,280]]
        alpha = np.zeros((240,720),np.float32)
        cv.rectangle(alpha,(16,6),(702,232),1,9)
        photo = np.full((*alpha.shape,3),(18,22,36),np.uint8)
        lens = np.zeros_like(alpha)
        lens[7:232,17:702] = 1
        image = np.full((H,W,3),(20,23,35),np.uint8)
        for angle in (-24,0,24):
            view = Portrait(image,p,angle,1)
            for tinted in (True,False):
                asset = (photo,alpha,lens,None,tinted)
                scene = view,asset,dict(width_mm=140,scale=1.85),view
                with patch("tryon.render._rim_light"):
                    original = render(*scene)
                lit = render(*scene)
                for attr in ("rim","texture","support","lens"):
                    np.testing.assert_array_equal(getattr(lit,attr),getattr(original,attr))
                changes = cv.absdiff(lit.image,original.image).max(axis=2)
                self.assertFalse(changes[lit.rim==0].any())
                self.assertTrue(changes[lit.rim>0].any())
        self.assertTrue((image==(20,23,35)).all())
        self.assertTrue((photo==(18,22,36)).all())
