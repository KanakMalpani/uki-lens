"""Stock-photo selection with clear, folded and fully tinted lenses."""
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from tryon.catalog import Frame, product_front


class FrontSourceTests(unittest.TestCase):
    def setUp(self):
        self.front = np.full((80, 180, 3), 255, np.uint8)
        for x in (45, 134):
            cv.ellipse(self.front, (x, 40), (40, 36), 0, 0, 360, (40, 40, 40), 6)
        self.front[20:30, 80:100] = 40
        self.folded = self.front.copy()
        self.folded[32:46, :] = 60
        # Make the open photo a little less symmetric than the folded one.
        cv.line(self.front, (8, 23), (27, 55), (35, 35, 35), 4)

    def select(self, first, second):
        frame = Frame("1", Path("stock_a.jpg"), None, None, None,
                      alternatives=(Path("stock_b.jpg"),))
        with patch("tryon.catalog.crop", side_effect=[first, second]):
            return product_front(frame)

    def test_prefers_unobstructed_front_in_either_order(self):
        self.assertIs(self.select(self.folded, self.front), self.front)
        self.assertIs(self.select(self.front, self.folded), self.front)

    def test_solid_tints_are_not_a_folded_arm(self):
        tinted = self.folded.copy()
        for x in (45, 134):
            cv.ellipse(tinted, (x, 40), (39, 35), 0, 0, 360, (70, 80, 90), -1)
        self.assertIs(self.select(tinted, self.front), tinted)

    def test_preserves_only_viable_front(self):
        side = np.full_like(self.front, 255)
        side[:, :50] = 40
        self.assertIs(self.select(self.folded, side), self.folded)
