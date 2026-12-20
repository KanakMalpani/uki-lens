"""Guard the studio dye at ambiguous clothing and skin boundaries."""
import unittest

import numpy as np

from tryon.face import H, W, refine_collar


class CollarTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((H, W), 100, np.uint8)
        self.gray[560:, 290:440] = 160
        self.gray[560::3, 290:440] = 195
        self.body = np.zeros((H, W), np.float32)
        self.body[420:, 50:250] = .9
        self.body[560:, 290:440] = .9
        self.cloth = np.zeros_like(self.body)
        self.cloth[540:, 250:290] = 1
        self.hair = np.zeros_like(self.body)
        self.face = np.zeros_like(self.body)

    def refine(self, mirror=False):
        cloth = self.cloth.copy()
        inputs = cloth, self.gray, self.body, self.hair, self.face
        if mirror:
            inputs = [a[:, ::-1] for a in inputs]
        refine_collar(*inputs)
        return cloth

    def test_texture_behind_collar_is_dyed_in_either_direction(self):
        self.hair[572:590, 330:340] = .85
        self.face[565:570, 295:311] = .8
        for mirror in (False, True):
            result = self.refine(mirror)
            self.assertGreater(result[600:, 320:410].min(), .99)
            keep = (self.hair+self.face > 0) | (self.body == 0)
            keep[:, :250] = True
            np.testing.assert_array_equal(result[keep], self.cloth[keep])

    def test_connected_skin_and_missing_collar_are_left_alone(self):
        self.body[545:550, 245:300] = .9
        self.body[545:560, 290:300] = .9
        np.testing.assert_array_equal(self.refine(), self.cloth)
        self.body[545:560, 245:300] = 0
        self.cloth.fill(0)
        np.testing.assert_array_equal(self.refine(), self.cloth)

    def test_smooth_exposed_shoulder_and_neck_coloured_texture_are_preserved(self):
        self.gray[560:, 290:440] = 185
        np.testing.assert_array_equal(self.refine(), self.cloth)
        self.gray[560:, 290:440] = 90
        self.gray[560::3, 290:440] = 125
        np.testing.assert_array_equal(self.refine(), self.cloth)
