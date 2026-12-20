"""The photographed outside arm must agree at portrait and close-up scale."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from tryon.catalog import Frame
from tryon.temple import arm_source, detail_crop, side_layers, _separate_arm


class ArmSourceTests(unittest.TestCase):
    def test_two_arms_share_one_surface_with_a_measured_taper(self):
        side = np.full((320, 1000, 3), 255, np.uint8)
        side[25:56] = 110
        cv.fillConvexPoly(side, np.int32([[380, 128], [851, 105], [851, 151], [380, 151]]),
                          (34, 49, 70))
        side[120:135, 695:735] = 195
        with TemporaryDirectory() as directory:
            path = Path(directory) / "side.png"
            path.write_bytes(cv.imencode(".png", side)[1].tobytes())
            frame = Frame("1", path, path, None, None)
            with patch("tryon.catalog.crop", return_value=side) as crop:
                arm, detail = arm_source(frame)
                self.assertIs(side_layers(frame, arm)[1], detail)
                crop.assert_called_once()
            self.assertFalse(detail.broad)
            self.assertLess(detail.taper[10], .7)
            self.assertAlmostEqual(detail.taper[-50], 1, delta=.05)
            np.testing.assert_array_equal(detail[0][10, 5], [34, 49, 70])
            self.assertEqual(int(detail[0].max()), 195)
            np.testing.assert_array_equal(arm, cv.resize(detail[0], arm.shape[1::-1],
                                                        interpolation=cv.INTER_AREA))
            with patch("tryon.temple.panel_for", return_value="mesh"):
                self.assertEqual(side_layers(frame, arm), ("mesh", None))

    def test_glare_in_one_arm_does_not_become_two_arms(self):
        side = np.full((320, 1000, 3), 255, np.uint8)
        side[105:172] = 165
        side[118:156] = 237
        self.assertIsNone(_separate_arm(side))

    def test_mark_keeps_its_distance_from_hinge_on_both_turns(self):
        side = np.full((320, 1000, 3), 255, np.uint8)
        side[25:56] = 110
        side[100:144] = 40
        side[115:130, 720:762] = 200
        _, accent = _separate_arm(side)
        for flip in (False, True):
            image = np.full((148, 190, 3), 40, np.uint8)
            mask = np.zeros(image.shape[:2], np.uint8)
            mask[64:84] = 255
            empty = np.zeros_like(mask, np.float32)
            mat = np.float32([[(-189 if flip else 189)/235, 0, 189 if flip else 0],
                              [0, 1, 64], [0, 0, 1]])
            close, _ = detail_crop(image, mask, empty, empty, None, mask > 0,
                                   accent=accent, arm_transform=mat)
            x = np.where(image[:, :, 0] > 140)[1].mean()
            self.assertAlmostEqual(189-x if flip else x, 144, delta=2)
            reduced = cv.resize(close, (190, 148), interpolation=cv.INTER_AREA)
            np.testing.assert_array_equal(image, reduced)
