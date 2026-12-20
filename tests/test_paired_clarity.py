"""Offline checks for the optional bare-portrait detail pass."""
from dataclasses import replace
import unittest

import cv2 as cv
import numpy as np

from eval.paired_clarity import enhance
from tryon.face import Portrait


def sample():
    shape = (400, 400)
    points = np.zeros((478, 3), np.float32)
    points[[10, 152, 33, 133, 263, 362, 172, 61, 397, 291], :2] = [
        (200, 50), (200, 350), (80, 150), (130, 150), (320, 150), (270, 150),
        (70, 280), (160, 275), (330, 280), (240, 275)]
    pattern = np.sin(np.arange(400) * np.pi / 3) * 36
    image = np.broadcast_to(np.array([70, 125, 190]) + pattern[:, None],
                            (*shape, 3)).astype(np.uint8)
    return Portrait(image, points, 0, None, np.zeros(shape, np.float32),
                    np.ones(shape, np.float32))


class ClarityTest(unittest.TestCase):
    def test_only_near_side_improves_without_pose_or_chroma_changes(self):
        front = sample()
        blurred = cv.GaussianBlur(front.image, (0, 0), 1.25)
        for angle in (55, -55):
            view = replace(front, image=blurred.copy(), angle=angle)
            enhanced = enhance(None, None, front, view)
            delta = enhanced.image.astype(int) - blurred
            np.testing.assert_array_equal(view.image, blurred)
            self.assertIs(enhanced.points, view.points)
            self.assertEqual(enhanced.angle, angle)
            np.testing.assert_array_equal(delta[..., 0], delta[..., 1])
            np.testing.assert_array_equal(delta[..., 0], delta[..., 2])
            self.assertLessEqual(np.abs(delta).max(), 12)
            near, far = (105, 295) if angle > 0 else (295, 105)
            for y in (150, 280):
                patch = np.s_[y-15:y+15, near-15:near+15, 1]
                self.assertGreater(enhanced.image[patch].std(), blurred[patch].std())
                self.assertLess(abs(delta[patch].mean()), .1)
            self.assertFalse(delta[:, far-60:far+60].any())

    def test_hair_and_nonface_pixels_protected(self):
        front = sample()
        view = replace(front, image=cv.GaussianBlur(front.image, (0, 0), 1.25),
                       angle=55, hair=front.hair.copy(), skin=front.skin.copy())
        view.hair[:135] = 1
        view.skin[280:] = 0
        enhanced = enhance(None, None, front, view, strength=1)
        self.assertFalse(np.array_equal(enhanced.image, view.image))
        np.testing.assert_array_equal(enhanced.image[:135], view.image[:135])
        np.testing.assert_array_equal(enhanced.image[280:], view.image[280:])

    def test_unstructured_pixel_noise_is_suppressed(self):
        front = sample()
        noise = np.random.default_rng(44).normal(0, 6, front.image.shape[:2])
        image = (128 + np.repeat(noise[..., None], 3, axis=2)).astype(np.uint8)
        view = replace(front, angle=55, image=image)
        for strength in (.5, 1.):
            result = enhance(None, None, front, view, strength=strength)
            delta = result.image.astype(int) - image
            self.assertLess(delta[130:170, 85:125].std(), .5)

    def test_noop_if_unneeded_disabled_or_unsupported(self):
        front = sample()
        view = replace(front, angle=55)
        self.assertIs(enhance(None, None, front, view), view)
        view = replace(view, image=cv.GaussianBlur(front.image, (0, 0), 1.25))
        self.assertIs(enhance(None, None, front, view, strength=0), view)
        with self.assertRaises(ValueError):
            enhance(None, None, front, view, strength=1.1)
        for other in (replace(view, angle=0), replace(view, hair=None),
                      replace(view, points=front.points * np.nan), replace(view, skin=None)):
            self.assertIs(enhance(None, None, front, other), other)
