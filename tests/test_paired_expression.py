"""CPU-only expression comparisons on synthetic landmark pairs."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from eval import paired_expression as correction
from tryon.face import Portrait, Reject


def portrait(angle, gap, lift=0):
    p = np.zeros((478, 3), np.float32)
    p[:, 0] = 150
    p[454] = [250, 0, 100*np.tan(np.radians(angle))]
    p[[10, 152], 1] = [50, 350]
    p[[13, 82, 81, 312, 311], 1] = 275 - gap/2
    p[[14, 87, 178, 317, 402], 1] = 275 + gap/2
    p[[61, 78, 95]] = [105, 275-lift, 8]
    p[[291, 308, 324]] = [195, 275-lift, 8]
    pixels = np.indices((400, 300), dtype=np.float32)[0]
    return Portrait(pixels, p, angle, .7, np.zeros_like(pixels))


class PairedExpressionTests(unittest.TestCase):
    def setUp(self):
        self.front = portrait(0, 12)
        self.view = portrait(57, 4)
        self.reader = Mock()
        self.reader.feature.return_value = np.array([.72])

    def improve(self):
        return correction.improve(self.reader, np.ones(1), self.front, self.view)

    def test_vertical_order_locality_and_mirrored_smile(self):
        for angle, corner in [(57, 105), (-57, 195)]:
            view = portrait(angle, 4)
            result = correction._warp(view, .025, .012)
            self.assertGreater(result[275, corner], 278)
            self.assertTrue(np.all(np.diff(result, axis=0) > 0))
            self.assertLess(result[278, 150] - result[272, 150], 6)
            np.testing.assert_array_equal(result[:230], view.image[:230])
            np.testing.assert_array_equal(result[320:], view.image[320:])
            view.hair[275, corner] = 1
            self.assertIsNone(correction._warp(view, .025, .012))

    def test_preserves_fit_and_uses_the_displayed_front(self):
        self.reader.landmarks.side_effect = [
            self.front.points, self.view.points, portrait(57, 10).points]
        # Fitting anchors imply no drift. Only the lit pixels show the difference.
        self.front.points = self.view.points
        with patch.object(correction, "_quality", return_value=np.zeros(5)):
            result = self.improve()
        self.assertIsNot(result, self.view)
        self.assertIs(result.points, self.view.points)
        self.assertIs(result.hair, self.view.hair)
        self.assertIs(self.reader.landmarks.call_args.args[0], result.image)
        self.assertEqual(result.identity, .72)

    def test_no_unseen_teeth_no_failed_measurements(self):
        for points in [portrait(57, 0).points, self.front.points, np.zeros((468, 3)), Reject()]:
            self.reader.landmarks.side_effect = [self.front.points, points]
            self.assertIs(self.improve(), self.view)
        self.reader.feature.assert_not_called()

    def test_rejects_no_improvement_wrong_pose_and_weak_identity(self):
        for angle, gap, score in [(57, 4, .73), (50, 10, .73), (57, 10, .71), (57, 10, np.nan)]:
            self.reader.landmarks.side_effect = [
                self.front.points, self.view.points, portrait(angle, gap).points]
            self.reader.feature.side_effect = [np.array([.72]), np.array([score])]
            with patch.object(correction, "_quality", return_value=np.zeros(5)):
                self.assertIs(self.improve(), self.view)

    def test_rejects_eye_lid_gaze_jaw_or_shape_regressions(self):
        for metric in np.eye(5):
            self.reader.landmarks.side_effect = [
                self.front.points, self.view.points, portrait(57, 10).points]
            with patch.object(correction, "_quality", side_effect=[metric, np.zeros(5)]):
                self.assertIs(self.improve(), self.view)
        self.reader.feature.assert_not_called()
