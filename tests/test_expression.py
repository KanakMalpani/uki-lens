"""Asymmetric lip contours exercise sign, side selection and pose invariance."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from tryon.deep import _restore_expression
from tryon.expression import expression_error, match_corner
from tryon.face import Portrait


def portrait(angle=0):
    p = np.zeros((478, 3))
    p[[10, 152], 1] = [100, 400]
    p[[13, 82, 81, 312, 311], 1] = 310
    p[[14, 87, 178, 317, 402], 1] = 316
    p[[61, 78, 95]] = [-48, 301, 8]
    p[[291, 308, 324]] = [45, 307, 8]
    return SimpleNamespace(points=p, angle=angle)


class ExpressionTests(unittest.TestCase):
    def test_displacement_is_local_and_follows_the_correct_side(self):
        for angle, corner in [(56, 61), (-56, 291)]:
            pose = portrait(angle)
            pose.points[:, 0] += 160
            pixels = np.indices((450, 320), dtype=np.float32)[0]
            view = Portrait(pixels, pose.points, angle, .70)
            x, y = view.points[corner, :2].astype(int)
            for sign in [1, -1]:
                out = match_corner(view, sign * .015)
                self.assertGreater(sign * (out[y,x] - y), 3)
                np.testing.assert_array_equal(out[:245], pixels[:245])
                np.testing.assert_array_equal(out[:,160], pixels[:,160])
                np.testing.assert_array_equal(out[365:], pixels[365:])
            self.assertEqual(pixels[y,x], y)
            view.hair = np.ones_like(pixels)
            self.assertIsNone(match_corner(view, .015))

    def test_skip_unnecessary_correction_and_verify_measured_pixels(self):
        src = Portrait(np.zeros((450,320,3),np.uint8), portrait().points, 0, 1.)
        points = portrait(58).points
        points[:,0] += 160
        points[454, [0,2]] = [260, 160]
        view = Portrait(np.zeros((450,320,3),np.uint8), points, 58, .65)
        vision = Mock()
        ref = np.array([1.])
        self.assertIsNone(_restore_expression(vision, ref, src, view))
        vision.landmarks.assert_not_called()
        measured = points.copy()
        points[[61,78,95],1] += 6
        measured[[61,78,95],1] += 1
        # If lighting alone resolved the change, leave the displayed view alone.
        vision.landmarks.side_effect = [src.points, measured]
        self.assertIsNone(_restore_expression(vision, ref, src, view))
        vision.feature.assert_not_called()
        def measure(image):
            if image is src.image:
                return src.points
            if image is view.image:
                return points
            return vision.landmarks.return_value
        vision.landmarks.side_effect = measure
        vision.landmarks.return_value = measured
        vision.feature.return_value = np.array([.65])
        good = _restore_expression(vision, ref, src, view)
        self.assertIs(good.points, view.points)
        self.assertIsNot(good.image, view.image)
        for score in (.61, .40, np.nan):
            vision.feature.return_value = np.array([score])
            self.assertIsNone(_restore_expression(vision, ref, src, view))
        vision.feature.return_value = np.array([.65])
        for result in (points, np.zeros_like(points)):
            vision.landmarks.return_value = result
            self.assertIsNone(_restore_expression(vision, ref, src, view))
        measured[[14,87,178],1] += 3
        measured[[13,82,81],1] -= 3
        vision.landmarks.return_value = measured
        self.assertIsNone(_restore_expression(vision, ref, src, view))

    def test_rigid_turn_roll_pitch_and_crop_preserve_expression(self):
        for angle in (-60, 60):
            view = portrait(angle)
            for axes, degrees in [([0, 2], angle), ([0, 1], 12), ([1, 2], -8)]:
                c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
                view.points[:, axes] = view.points[:, axes] @ [[c, s], [-s, c]]
            view.points = view.points * .7 + [50, 120, 10]
            np.testing.assert_allclose(expression_error(portrait(), view), [0, 0], atol=1e-7)

    def test_compares_only_near_side_and_distinguishes_overcorrection(self):
        for sign, corners in [(1, [61, 78, 95]), (-1, [291, 308, 324])]:
            front, view = portrait(-sign * 6), portrait(sign * 60)
            view.points[corners, 1] += 6
            np.testing.assert_allclose(expression_error(front, view), [.02, .02])
            view.points[corners, 1] -= 12
            np.testing.assert_allclose(expression_error(front, view), [.02, -.02])
            view.angle *= -1
            self.assertEqual(expression_error(front, view), (0., 0.))

    def test_opening_cannot_compensate_for_lost_smile(self):
        front, view = portrait(), portrait(55)
        view.points[[13, 82, 81], 1] -= 3
        view.points[[14, 87, 178], 1] += 3
        np.testing.assert_allclose(expression_error(front, view), [.02, 0.])
        view.points[[61, 78, 95], 1] += 6
        np.testing.assert_allclose(expression_error(front, view), [.04, .02])

    def test_outlier_and_missing_evidence(self):
        front, view = portrait(), portrait(55)
        view.points[87, 1] -= 20
        view.points[95, 1] += 18
        self.assertEqual(expression_error(front, view), (0., 0.))
        for index, value in [(152, front.points[10]), (61, front.points[13]), (82, np.nan)]:
            view = portrait(55)
            view.points[[61, 78, 95], 1] += 6
            view.points[index] = value
            self.assertEqual(expression_error(front, view), (0., 0.))
