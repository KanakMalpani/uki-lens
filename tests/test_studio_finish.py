import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np

from eval.studio_finish import photographic_preview, structure, transmission
from eval.wide_compare import finish_side
from tryon import render
from tryon.face import Portrait


class StudioFinishTests(unittest.TestCase):
    def test_tint_retains_gradient_and_only_changes_face(self):
        rgb = np.full((24, 32, 3), 95, np.float32)
        glass = np.full(rgb.shape, (30, 80, 150), np.uint8)
        glass[12:] += 30
        skin = np.zeros(rgb.shape[:2], np.float32)
        skin[:, :16] = 1
        baseline = render._tinted_glass(rgb, glass, skin)
        edited = transmission(rgb, glass, skin)
        np.testing.assert_array_equal(edited[:, 16:], baseline[:, 16:])
        np.testing.assert_array_equal(transmission(rgb, glass, None),
                                      render._tinted_glass(rgb, glass, None))
        self.assertTrue((edited[18, 8] > edited[6, 8]).all())
        self.assertTrue((np.diff(edited[6, 8]) > 0).all())
        self.assertFalse(np.array_equal(edited, baseline))
        self.assertTrue(((edited >= 0) & (edited <= 255)).all())

    def test_preview_restores_renderer_even_after_failure(self):
        original = render._tinted_glass
        with self.assertRaises(RuntimeError), photographic_preview():
            self.assertIs(render._tinted_glass, transmission)
            raise RuntimeError("interrupted render")
        self.assertIs(render._tinted_glass, original)

    def test_structure_preserves_anchors_colour_and_protected_regions(self):
        tone = np.rint(90 + 45*np.sin(np.arange(192)*.43)).astype(np.uint8)
        image = np.tile(tone[None, :, None], (192, 1, 3)) + np.uint8([0, 30, 50])
        points = np.zeros((478, 3), np.float32)
        points[[10, 152], :2] = [[96, 12], [96, 180]]
        points[[33, 133], :2] = [60, 70]
        points[[263, 362], :2] = [132, 70]
        points[[13, 14], :2] = [96, 135]
        skin = np.zeros(image.shape[:2], np.float32)
        skin[40:170, 25:167] = 1
        hair = np.zeros_like(skin)
        hair[14:40, 25:167] = 1
        view = Portrait(image.copy(), points, 55., .76, hair, skin)
        for missing in (replace(view, skin=None), replace(view, hair=None)):
            self.assertIs(structure(missing), missing)
        edited = structure(view)
        np.testing.assert_array_equal(view.image, image)
        self.assertIs(edited.points, points)
        self.assertEqual(edited.image.dtype, np.uint8)
        delta = edited.image.astype(int) - image
        self.assertTrue(delta[20:35].any())
        self.assertTrue(delta[85:110].any())
        self.assertLessEqual(np.abs(delta).max(), 10)
        self.assertFalse(np.diff(delta, axis=2).any())
        self.assertFalse(delta[(skin == 0) & (hair == 0)].any())
        for x, y in ((60, 70), (132, 70), (96, 135)):
            self.assertFalse(delta[y-5:y+6, x-8:x+9].any())

    def test_finish_preserves_required_lip_improvement(self):
        view = Portrait(np.zeros((8,8,3),np.uint8), object(), -55., .76)
        reader = Mock()
        before = dict(identity=.76, yaw=-55., eye=.02, jaw=.01, expression=.020)
        previous = dict(before, expression=.0169)
        # Within .0005 of the previous edit, but less than .003 better overall.
        proposed = dict(before, expression=.0172)

        def measure(*args, identity_if):
            self.assertFalse(identity_if(proposed))
            return dict(proposed, identity=None)

        with (patch("eval.wide_compare.structure", return_value=replace(view, image=view.image+5)),
              patch("eval.wide_compare.measure", side_effect=measure) as check):
            result = finish_side(reader, np.ones(1), view, view, before, previous, corrected=True)
        check.assert_called_once()
        reader.feature.assert_not_called()
        self.assertIs(result, view)
