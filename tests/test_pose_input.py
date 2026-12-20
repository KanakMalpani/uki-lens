import unittest
from types import SimpleNamespace

import numpy as np

from tryon.pose_input import pose_input, shoulder_weights


class PoseInputTests(unittest.TestCase):
    def setUp(self):
        self.base = np.full((640, 640, 3), 255, np.uint8)
        self.base[:, 98:555] = (190, 195, 201)
        self.base[60:490, 180:460] = (88, 123, 165)
        self.cloth = np.zeros((640, 640), np.float32)
        self.cloth[490:, 98:555] = .92
        self.base[self.cloth > 0] = (48, 60, 72)
        self.bg = np.full_like(self.cloth, .92)
        self.bg[60:490, 180:460] = .02
        self.bg[self.cloth > 0] = .01
        self.masks = SimpleNamespace(source=self.base, masks=[
            SimpleNamespace(numpy_view=lambda: self.bg), None, None, None,
            SimpleNamespace(numpy_view=lambda: self.cloth)])

    def test_original_and_subject_unchanged_while_white_columns_receive_only_fabric(self):
        before = self.base.copy()
        result = pose_input(self.base, self.masks)
        np.testing.assert_array_equal(self.base, before)
        np.testing.assert_array_equal(result[60:, 180:460], before[60:, 180:460])
        np.testing.assert_array_equal(result[-1, 0], (48, 60, 72))
        np.testing.assert_array_equal(result[-1, -1], (48, 60, 72))
        self.assertTrue((result[492, 0] == 255).all())
        self.assertTrue((result[:60] == 255).all())

    def test_stale_and_missing_masks_do_nothing(self):
        other = self.base.copy()
        self.assertIs(pose_input(other, self.masks), other)
        self.assertIs(pose_input(self.base, None), self.base)

    def test_slim_garment_next_to_long_hair_is_not_extended(self):
        self.cloth[:, 144:510] = .1
        self.assertIs(pose_input(self.base, self.masks), self.base)

    def test_only_shoulder_features_are_replaced(self):
        repaired = pose_input(self.base, self.masks)
        weight = shoulder_weights(self.base, repaired, (64, 64), self.masks)
        self.assertEqual(weight.shape, (64, 64))
        self.assertFalse(weight[:34].any())
        self.assertFalse(weight[34:49, 18:46].any())
        self.assertAlmostEqual(float(weight[-1, 0]), 1., places=5)

    def test_skin_or_hair_and_natural_edges_do_not_supply_pixels(self):
        self.cloth[:, :150] = .1
        self.base[-1, -1] = 245
        self.assertIs(pose_input(self.base, self.masks), self.base)

    def test_one_sided_cut_and_interrupted_clothing(self):
        self.cloth[-50, 530:] = .05
        result = pose_input(self.base, self.masks)
        self.assertTrue((result[-1, -1] == 255).all())
        np.testing.assert_array_equal(result[-1, 0], (48, 60, 72))
