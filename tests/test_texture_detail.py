"""CPU-only detail checks, independent of landmark inference and pose warps."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tryon.profile_texture import _source_detail, surface_detail


def portrait(angle=0):
    points = np.zeros((478, 3), np.float32)
    points[1, 0] = 80
    points[4:7, :2] = [[10, 10], [70, 10], [10, 150]]
    return SimpleNamespace(image=np.full((160, 160, 3), 128, np.uint8), points=points,
                           angle=angle, skin=np.ones((160, 160), np.float32),
                           hair=np.zeros((160, 160), np.float32))


class TextureDetailTests(unittest.TestCase):
    def test_noise_is_subdued_but_resolved_strands_survive(self):
        source = portrait()
        noise = np.random.default_rng(44).normal(0, 6, (160, 160))
        source.image[:] = (128 + noise[:, :, None]).astype(np.uint8)
        self.assertLess(_source_detail(source.image).std(), 1)
        source.image[:] = 128
        source.image[:, ::5] = 108
        self.assertGreater(_source_detail(source.image).std(), 4)

    @patch("tryon.profile_texture._triangles", return_value=np.array([[4, 5, 6]]))
    def test_both_turns_preserve_colour_and_ignore_hidden_triangles(self, triangles):
        for angle in (55, -55):
            source, view = portrait(), portrait(angle)
            if angle < 0:
                for item in (source, view):
                    item.points[4:7, 0] = 160 - item.points[4:7, 0]
            source.image[:, ::5] = 108
            view.image[:] = [2, 80, 252]
            result = surface_detail(source, view)
            delta = result.astype(int) - view.image
            self.assertTrue(delta.any())
            self.assertGreaterEqual(delta.min(), -2)
            self.assertLessEqual(delta.max(), 3)
            np.testing.assert_array_equal(delta[:, :, 0], delta[:, :, 2])
            view.angle *= -1
            np.testing.assert_array_equal(surface_detail(source, view), view.image)

    def test_missing_masks_and_invalid_geometry_skip_detail(self):
        source, view = portrait(), portrait(55)
        source.points[4, 0] = np.nan
        self.assertIs(surface_detail(source, view), view.image)
        view.hair = None
        self.assertIs(surface_detail(portrait(), view), view.image)
