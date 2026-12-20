"""Tight product crops should not extend white studio pixels into a rim."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from tryon.catalog import Frame, cutout


class CatalogueBorderTests(unittest.TestCase):
    def test_transparent_border_preserves_top_rim_and_enclosed_highlights(self):
        for level, glass in ((40, 255), (195, 255), (40, 118)):
            with self.subTest(rim=level, glass=glass):
                photo = np.full((240, 720, 3), 255, np.uint8)
                for x in (18, 376):
                    cv.rectangle(photo, (x, 1), (x + 325, 237), (level,) * 3, -1)
                    cv.rectangle(photo, (x + 18, 20), (x + 307, 218), (glass,) * 3, -1)
                    # Real material reaches the top only along part of the rim.
                    photo[0, x + 20:x + 80] = level
                    photo[9, x + 200] = 255
                cv.rectangle(photo, (338, 70), (383, 88), (level,) * 3, -1)
                with patch("tryon.catalog.product_front", return_value=photo):
                    _, alpha, _, _, tinted = cutout(Frame("1", None, None, None, None))
                self.assertEqual(tinted, glass < 255)
                self.assertEqual(float(alpha[0, 120:300].max()), 0)
                self.assertEqual(float(alpha[0, 50:80].min()), 1)
                self.assertEqual(float(alpha[1, 120:300].min()), 1)
                self.assertEqual(float(alpha[9, 218]), 1)
