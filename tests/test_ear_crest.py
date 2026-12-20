"""Profile ear registration when yaw compresses the cheek span."""
from types import SimpleNamespace
import unittest

import cv2 as cv
import numpy as np

from tryon.render import _ear_root


class EarCrestTests(unittest.TestCase):
    def setUp(self):
        points = np.zeros((478, 3), np.float32)
        points[[234, 454]] = [[180, 290, -110], [320, 290, 110]]
        points[[127, 356]] = [[150, 290, 0], [350, 290, 0]]
        self.view = SimpleNamespace(points=points, skin=np.zeros((640, 512), np.float32))

    def test_high_helix_is_seated_inboard_of_crest_on_both_turns(self):
        for side, center in ((-1, 103), (1, 397)):
            cv.ellipse(self.view.skin, (center, 297), (27, 40), 0, 0, 360, 1, -1)
            x, y = _ear_root(self.view, np.eye(2), side, profile=True)
            self.assertTrue(0 < side * (center-x) < 16)
            self.assertTrue(257 <= y <= 263)

    def test_hidden_ear_or_high_flat_hairline_remains_unresolved(self):
        for skin in (0, 1):
            self.view.skin[257:, :] = skin
            for side in (-1, 1):
                self.assertIsNone(_ear_root(self.view, np.eye(2), side, profile=True))
                self.assertIsNone(_ear_root(self.view, np.eye(2), side))
