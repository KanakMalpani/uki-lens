"""Visible lower arcs must survive neutral studio-shadow removal."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from tryon.catalog import Frame, cutout


class LowerRimTests(unittest.TestCase):
    def test_clear_lower_arc_and_separate_floor_reflection(self):
        for wide, level in [(True, 219), (False, 188)]:
            with self.subTest(wide=wide):
                photo = np.full((240,720,3),255,np.uint8)
                for x in (180,539):
                    # A dark top and a light neutral lower arc.
                    cv.ellipse(photo,(x,115),(150,108),0,0,180,(level,)*3,12 if wide else 3)
                    cv.ellipse(photo,(x,115),(150,108),0,180,360,(52,)*3,20)
                    cv.line(photo,(x-88,238),(x+88,238),(227,)*3,1)
                cv.line(photo,(322,90),(399,90),(60,)*3,12)
                with patch("tryon.catalog.product_front",return_value=photo):
                    _,alpha,_,_,tinted = cutout(Frame("1",None,None,None,None))
                self.assertFalse(tinted)
                for x in (180,539):
                    arc = alpha[214:232,x-52:x+52]
                    self.assertGreater(float(arc.max(0).min()),.5)
                    self.assertFalse(alpha[237:,x-65:x+65].any())
