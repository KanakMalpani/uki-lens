"""Exercise catalogue extraction against known hardware and lens boundaries."""
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from tryon.catalog import Frame, cutout


class ProductIdentityTests(unittest.TestCase):
    def test_thick_endpieces_folded_temple_and_neutral_floor_shadow(self):
        for tint in (False, True):
            with self.subTest(tint=tint), tempfile.TemporaryDirectory() as folder:
                shape = (256,720)
                hardware = np.zeros(shape,np.uint8)
                glass = np.zeros(shape,np.uint8)
                for x in (180,539):
                    cv.ellipse(hardware,(x,121),(157,121),0,0,360,1,-1)
                    cv.ellipse(glass,(x,121),(123,100),0,0,360,1,-1)
                cv.rectangle(hardware,(0,40),(719,91),1,-1)
                hardware[glass>0] = 0
                photo = np.full((*shape,3),255,np.uint8)
                photo[hardware>0] = (35,39,45)
                if tint:
                    photo[glass>0] = (55,148,229)
                cv.line(photo,(68,83),(161,177),(24,28,32),15)
                cv.ellipse(photo,(180,249),(115,6),0,0,360,(197,197,197),-1)
                photo = np.pad(photo,((20,20),(20,20),(0,0)),constant_values=255)
                path = Path(folder)/"front.png"
                self.assertTrue(cv.imwrite(str(path),photo))
                product,alpha,lens,_,tinted = cutout(Frame("4",path,None,None,None))
                self.assertEqual(tinted,tint)
                self.assertEqual(alpha.shape,shape)
                self.assertGreater((alpha[hardware>0]>.9).mean(),.99)
                self.assertGreater(alpha[56,45],.95)
                self.assertLess(alpha[133,117],.05)
                self.assertGreater(lens[133,117],.95)
                if tint:
                    np.testing.assert_allclose(product[133,117],[55,148,229],atol=1)
                self.assertLess(alpha[244:].max(),.05)
                self.assertGreater(alpha[241,180],.95)
