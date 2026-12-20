"""Photographed inlays, tested on synthetic catalogue pixels only."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import cv2 as cv
import numpy as np

from tryon.temple import accent_for, arm_u, detail_crop


class ArmDetailTests(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.frame = SimpleNamespace(front=base/"front.png", temple=base/"side.png")
        self.arm = np.full((22,236,3),40,np.uint8)
        # Full-height ends keep the catalogue crop fixed around the arm.
        self.photo = np.full((320,1000,3),255,np.uint8)
        self.photo[:, :10] = self.photo[:, -10:] = 40
        self.photo[96:140] = 40
        self.photo[104:130,720:764] = (175,204,230)
        self.photo[104:117,733:749] = 40
        self.save()

    def save(self):
        self.frame.temple.write_bytes(cv.imencode(".png", self.photo)[1].tobytes())

    def test_cache_revision_and_no_studio_edges(self):
        accent = accent_for(self.frame,self.arm)
        self.assertIsNotNone(accent)
        self.assertIs(accent,accent_for(self.frame,self.arm))
        rgb,mask = accent
        self.assertEqual(mask.shape,(44,472))
        np.testing.assert_array_equal(rgb[21,345],[175,204,230])
        self.assertEqual(mask[21,345],1)
        self.assertFalse(mask[:, :300].any())
        self.photo[96:140] = 40
        self.photo[108:140,720:764] = 255  # backdrop connected to the lower edge
        self.photo[107:110,543:650] = 198  # thin reflection
        self.save()
        self.assertIsNone(accent_for(self.frame,self.arm))

    def test_invalid_inputs_are_no_op(self):
        for arm in (None, self.arm[:4], self.arm[:,:100], self.arm.astype(float), self.arm+170):
            self.assertIsNone(accent_for(self.frame,arm))
        self.frame.temple.write_bytes(b"bad photo")
        self.assertIsNone(accent_for(self.frame,self.arm))
        self.frame.temple = None
        self.assertIsNone(accent_for(self.frame,self.arm))

    def test_portrait_comes_from_same_closeup_only_inside_visible_arm_on_both_turns(self):
        accent = accent_for(self.frame,self.arm)
        for flip in (False,True):
            image = np.full((148,190,3),40,np.uint8)
            arm = np.zeros(image.shape[:2],np.uint8)
            arm[64:85] = 255
            arm[75] = 128
            rim,lens = (np.zeros(arm.shape,'f') for _ in range(2))
            rim[76],lens[77] = 1,1
            mat = np.array([[(-189 if flip else 189)/235,0,189 if flip else 0],
                            [0,20/21,64],[0,0,1]],dtype='f')
            close,panel = detail_crop(image,arm,rim,lens,None,arm>0,
                                      accent=accent,arm_transform=mat)
            self.assertFalse(panel)
            changed = np.any(image!=40,axis=2)
            self.assertGreater(changed.sum(),100)
            self.assertFalse(changed[(arm<250)|(rim>0)|(lens>0)].any())
            reduced = cv.resize(close,(190,148),interpolation=cv.INTER_AREA)
            np.testing.assert_array_equal(image,reduced)
            # The two wings of the inlay retain their original orientation.
            x = np.where(changed)[1].mean()
            self.assertAlmostEqual(arm_u((189-x if flip else x)*235/189,236),181,delta=3)

    def test_taper_endpoints_and_interior(self):
        x = np.array([0,117.5,235])
        np.testing.assert_allclose(arm_u(x,236), [0,.54*117.5/.77,235])
