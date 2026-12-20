"""Synthetic tests for the offline, pre-eyewear detail candidate."""
from dataclasses import replace
import unittest

import cv2 as cv
import numpy as np

from tryon.texture_recovery import recover
from tryon.face import Portrait


def portraits():
    p = np.zeros((478, 3), np.float32)
    p[[10, 152, 33, 133, 263, 362, 172, 397], :2] = [
        (200, 50), (200, 350), (80, 150), (130, 150),
        (320, 150), (270, 150), (70, 280), (330, 280)]
    p[[61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91], :2] = [
        (160, 275), (170, 267), (185, 265), (200, 267), (215, 265), (230, 267),
        (240, 275), (230, 283), (215, 285), (200, 287), (185, 285), (170, 283)]
    pattern = np.sin(np.arange(400) * np.pi / 3) * 36
    image = np.broadcast_to(np.array([70, 125, 190]) + pattern[:, None],
                            (400, 400, 3)).astype(np.uint8)
    mask = np.ones((400, 400), np.float32)
    front = Portrait(image, p, 0, None, np.zeros_like(mask), mask)
    return front, replace(front, image=cv.GaussianBlur(image, (0, 0), 1.25), angle=55)


class TextureRecoveryTest(unittest.TestCase):
    def test_soft_detail_recovers_on_visible_side_only(self):
        front, base = portraits()
        original = base.image.copy()
        for angle in (55, -55):
            view = replace(base, angle=angle)
            result = recover(front, view)
            self.assertIs(result.points, view.points)
            self.assertEqual(result.angle, angle)
            np.testing.assert_array_equal(view.image, original)
            near, far = (105, 295) if angle > 0 else (295, 105)
            for y in (150, 280):
                patch = np.s_[y-15:y+15, near-15:near+15, 1]
                self.assertLess(np.abs(result.image[patch].astype(int) - front.image[patch]).mean(),
                                np.abs(original[patch].astype(int) - front.image[patch]).mean())
            np.testing.assert_array_equal(result.image[:, far-42:far+42], original[:, far-42:far+42])
            np.testing.assert_array_equal(result.image[268:282, 170:230], original[268:282, 170:230])

    def test_occlusion_and_channel_limits_even_in_overlaps(self):
        front, view = portraits()
        view = replace(view, skin=view.skin.copy(), hair=view.hair.copy())
        view.hair[:135] = 1
        view.skin[290:] = 0
        view.image[148:153, 96:120, 0] = 0
        view.image[148:153, 96:120, 2] = 255
        result = recover(front, view)
        change = result.image.astype(int) - view.image
        self.assertTrue(change.any())
        self.assertLessEqual(np.abs(change).max(), 8)
        np.testing.assert_array_equal(change[..., 0], change[..., 1])
        np.testing.assert_array_equal(change[..., 0], change[..., 2])
        self.assertFalse(change[:135].any())
        self.assertFalse(change[290:].any())
        self.assertFalse(change[148:153, 96:120].any())

    def test_no_source_pixel_transfer_or_noise_amplification(self):
        front, base = portraits()
        flat = np.full_like(base.image, 128)
        view = replace(base, image=flat)
        self.assertIs(recover(front, view), view)
        noise = np.random.default_rng(7).normal(0, 6, (*flat.shape[:2], 1))
        view = replace(base, image=(flat + noise).astype(np.uint8))
        change = recover(front, view).image.astype(int) - view.image
        self.assertLess(change[130:170, 85:125].std(), .2)

    def test_skip_missing_evidence_and_already_sharp_turns(self):
        front, base = portraits()
        for view in (replace(base, angle=0), replace(base, hair=None),
                     replace(base, skin=base.skin[:-1]), replace(base, image=front.image),
                     replace(base, points=base.points * np.nan)):
            self.assertIs(recover(front, view), view)
        for source in (replace(front, angle=45), replace(front, hair=None),
                       replace(front, points=front.points[:100]), replace(front, image=base.image)):
            self.assertIs(recover(source, base), base)
