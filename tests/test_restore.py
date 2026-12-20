"""Synthetic safety checks for removing an existing frame."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from tryon.restore import EYES, FrameCleaner, frame_mask


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.points = np.zeros((478, 3), np.float32)
        self.frame = np.zeros((640, 640), np.float32)
        self.eyes = np.zeros_like(self.frame, dtype=np.uint8)
        for x, iris, indices in zip((270, 370), (468, 473), EYES):
            self.points[iris, :2] = (x, 280)
            contour = cv.ellipse2Poly((x, 280), (22, 10), 0, 0, 315, 45)
            self.points[list(indices), :2] = contour
            cv.fillConvexPoly(self.eyes, contour, 1)
            # Dilation of the top rim would reach the eye without protection.
            cv.rectangle(self.frame, (x-40, 267), (x+40, 305), 1, 4)
        cv.line(self.frame, (310, 277), (330, 277), 1, 4)

    def test_cleaner_preserves_both_eyes_and_every_unmasked_pixel(self):
        mask = frame_mask(self.frame, self.points)
        self.assertIsNotNone(mask)
        self.assertTrue(mask[277, [230, 320, 410]].all())
        self.assertFalse(mask[self.eyes > 0].any())

        image = np.random.default_rng(0).integers(0, 255, (640, 640, 3), np.uint8)
        expected = image.copy()
        expected[mask > 0] = 255
        with patch("tryon.restore.torch.jit.load") as load:
            model = load.return_value.eval.return_value.to.return_value
            # Overwrite the entire crop, even where the model mask is zero.
            model.side_effect = lambda rgb, area: torch.ones_like(rgb)
            actual = FrameCleaner("mock.pt", "cpu").apply(image, mask)
        np.testing.assert_array_equal(actual, expected)

    def test_nonfinite_input_cannot_authorize_reconstruction(self):
        self.frame[280,270] = np.nan
        self.assertIsNone(frame_mask(self.frame, self.points))
        self.frame[280,270] = 0
        self.points[33,0] = np.inf
        self.assertIsNone(frame_mask(self.frame, self.points))

    def test_reject_opaque_lens_on_either_eye(self):
        for x in (270, 370):
            with self.subTest(x=x):
                opaque = self.frame.copy()
                opaque[267:305, x-40:x+40] = 1
                self.assertIsNone(frame_mask(opaque, self.points))

    def test_reject_oversized_frame_with_visible_eyes(self):
        self.frame[300:380, 200:440] = 1
        self.assertIsNone(frame_mask(self.frame, self.points))

    def test_reject_one_sided_and_missing_detections(self):
        for side in (slice(None, 320), slice(320, None), slice(None)):
            with self.subTest(removed=side):
                partial = self.frame.copy()
                partial[:, side] = 0
                self.assertIsNone(frame_mask(partial, self.points))
