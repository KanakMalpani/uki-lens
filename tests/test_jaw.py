"""Jaw ranking should follow the near side through a rigid head turn."""
import unittest
from types import SimpleNamespace

import numpy as np

from tryon.jaw import _LIPS, adjust_jaw, apply_mouth_lift, jaw_error, jaw_shift, mouth_lift


def portrait(angle=0, right=0., left=0., lower=0.):
    p = np.zeros((478, 3))
    p[152, 1] = 100
    p[[2, 13, 14, 17], 1] = np.array([64, 72, 75, 80]) + lower
    for sign, offset, indices in (
        (-1, right, [132, 58, 172, 136, 150, 149, 176, 148]),
        (1, left, [361, 288, 397, 365, 379, 378, 400, 377]),
    ):
        chord = np.array([sign * 40, -40, 20])
        normal = np.array([sign, 1, 0]) / np.sqrt(2)
        bow = np.array([0., 5., 8., 11., 13., 11., 8., 5.])
        bow[1:] += offset
        p[indices] = p[152] + np.outer(np.arange(8, 0, -1) / 8, chord) + np.outer(bow, normal)
    return SimpleNamespace(points=p, angle=angle)


class JawTests(unittest.TestCase):
    def test_low_mouth_requires_both_spacing_measures_and_a_short_chin(self):
        source = portrait()
        view = portrait(55, right=4, lower=4)
        source.points[_LIPS, 1] = 75
        view.points[_LIPS, 1] = 79
        view.points[[61, 291], 0] = [-10, 10]
        change = jaw_shift(source, view)
        # Nose followed the mouth. The deficit is entirely in the chin.
        self.assertEqual(mouth_lift(source, view, change), 0)
        view.points[2, 1] -= 4
        self.assertGreater(mouth_lift(source, view, change), 0)
        for unsupported in (None, -.04, .01, .1, np.nan):
            self.assertEqual(mouth_lift(source, view, unsupported), 0)
        # The projected excess disappears in 3-D.
        source.points[2, 2] = 12
        self.assertEqual(mouth_lift(source, view, change), 0)
        source.points[2, 2] = 0
        view.points[37, 1] = np.nan
        self.assertEqual(mouth_lift(source, view, change), 0)

    def test_lift_keeps_lip_contour_rigid_and_nose_chin_and_ears_fixed(self):
        for angle in (55, -55):
            source = portrait()
            view = portrait(angle, right=5, left=5, lower=5)
            view.points[2, 1] = source.points[2, 1]
            for item, dy in ((source, 0), (view, 5)):
                p = item.points
                p[_LIPS, 1] = 75 + dy
                p[[0, 37, 17], 1] = np.array([72, 71, 80]) + dy
                p[[61, 291], 0] = [-12, 8] if angle > 0 else [-8, 12]
                p[:] = p * 3 + [200, 50, 0]
            lift = mouth_lift(source, view, jaw_shift(source, view))
            self.assertEqual(lift, 5)
            y = np.indices((400, 400), dtype=np.float32)[0]
            my = y.copy()
            apply_mouth_lift(view, my, lift)
            x, row = view.points[_LIPS, :2].astype(int).T
            np.testing.assert_array_equal(my[row-lift, x], row)
            np.testing.assert_array_equal(my[:243], y[:243])
            np.testing.assert_array_equal(my[350:], y[350:])
            np.testing.assert_array_equal(my[:, [100, 300]], y[:, [100, 300]])
            self.assertTrue(np.all(np.diff(my, axis=0) > 0))

    def test_scale_roll_pitch_yaw_and_crop_do_not_change_the_score(self):
        for angle in (-60, 60):
            for delta in (0, 4):
                view = portrait(angle, right=delta, left=delta)
                for axes, degrees in [([0, 2], angle), ([0, 1], 16), ([1, 2], -9)]:
                    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
                    view.points[:, axes] = view.points[:, axes] @ [[c, s], [-s, c]]
                view.points = view.points * 2.7 + [50, 100, -40]
                self.assertAlmostEqual(jaw_error(portrait(), view), delta / 200)

    def test_same_side_even_with_asymmetric_source_and_missing_far_mesh(self):
        front = portrait(-6, right=2, left=-1)
        view = portrait(54, right=2, left=5)
        self.assertAlmostEqual(jaw_error(front, view), 0.)
        view.angle *= -1
        view.points[[132, 58]] = np.nan
        self.assertAlmostEqual(jaw_error(front, view), .03)

    def test_lower_face_and_contour_cannot_cancel_each_other(self):
        for delta in (-4, 4):
            view = portrait(55, right=4, lower=delta)
            self.assertAlmostEqual(jaw_error(portrait(), view), .04)
            view.points[172, 2] += 5
            view.points[14, 1] += 3
            self.assertAlmostEqual(jaw_error(portrait(), view), .04)

    def test_shift_uses_only_the_three_lips_and_near_contour(self):
        for angle, delta in ((55, 4), (-55, -4)):
            view = portrait(angle, right=3, left=-3, lower=delta)
            view.points[[2, 14], 1] -= 2 * delta
            view.points = view.points * 3 + [20, 30, 40]
            self.assertAlmostEqual(jaw_shift(portrait(), view), delta / 100)
            view.angle *= -1
            self.assertIsNone(jaw_shift(portrait(), view))

    def test_shift_needs_a_matching_change_in_both_measurements(self):
        for bow, lower in [(0, 4), (4, 0), (-4, 4), (4, -4)]:
            self.assertIsNone(jaw_shift(portrait(), portrait(55, right=bow, lower=lower)))

    def test_unknown_meshes_are_neutral(self):
        for index, value in [(152, 0), (2, np.nan), (132, [0, 100, 0]),
                             (149, np.inf), (176, [0, 100, 0])]:
            view = portrait(55, right=5, lower=4)
            view.points[index] = value
            self.assertEqual(jaw_error(portrait(), view), 0.)
            self.assertIsNone(jaw_shift(portrait(), view))
        view = portrait(55, right=5, lower=4)
        for source in (None, view.points[:100], view.points[:, :2], np.zeros_like(view.points)):
            self.assertEqual(jaw_error(SimpleNamespace(points=source), view), 0.)
            self.assertIsNone(jaw_shift(SimpleNamespace(points=source), view))
        for angle in (0, np.nan):
            view.angle = angle
            self.assertEqual(jaw_error(portrait(), view), 0.)
            self.assertIsNone(jaw_shift(portrait(), view))

    def test_jaw_map_is_local_bounded_and_mirrored(self):
        maps = []
        for angle in (55, -55):
            source = portrait()
            view = portrait(angle, right=4, left=4, lower=4)
            view.points += [100, 50, 0]
            view.points[[61, 291], 0] = [90, 110]
            y, x = np.indices((200, 201), dtype=np.float32)
            mx, my = x.copy(), y.copy()
            adjust_jaw(source, view, mx, my, jaw_shift(source, view))
            dx, dy = mx-x, my-y
            self.assertLess(dy[150,100], 0.)
            self.assertLessEqual(abs(dy[150,100]), 1.21)
            self.assertLess(np.hypot(dx, dy).max(), 3.4)
            self.assertGreater(np.max(dy), 1.)
            for field in (dx, dy):
                self.assertFalse(field[:90].any())
                self.assertFalse(field[:135,90:111].any())
            maps.append((dx, dy))
        np.testing.assert_allclose(maps[0][0], -maps[1][0][:,::-1], atol=2e-5)
        np.testing.assert_allclose(maps[0][1], maps[1][1][:,::-1], atol=2e-5)
