"""Fine pale rim regressions using a synthetic cropped studio photo."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from tryon.catalog import Frame, cutout


class DetailTests(unittest.TestCase):
    def test_folded_arm_above_lower_rim_and_shadow(self):
        photo = np.full((220,720,3),255,np.uint8)
        for x in (165,555):
            cv.ellipse(photo,(x,108),(145,108),0,0,360,(210,210,210),1)
            cv.line(photo,(x-136,56),(x-40,169),(170,182,220),6)
            cv.line(photo,(x-88,219),(x+88,219),(204,204,204),1)
        cv.line(photo,(301,70),(419,70),(170,182,220),5)
        with patch("tryon.catalog.product_front",return_value=photo):
            _,alpha,_,_,tint = cutout(Frame("1",None,None,None,None))
        self.assertFalse(tint)
        for x in (165,555):
            # A tip in the same column must not truncate the lower arc.
            self.assertGreater(alpha[209:216,x-40].max(),.8)
            self.assertLess(alpha[219,x-40],.05)
            # A fine curved edge should not fill to the top crop border.
            self.assertLess(alpha[0,x-32],.45)
            self.assertGreater(alpha[:6,x-32].max(),.8)
