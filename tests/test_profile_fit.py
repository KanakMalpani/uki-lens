"""Synthetic visible-eye checks for the optional profile renderer."""
from types import SimpleNamespace
import unittest

import cv2 as cv
import numpy as np

from tryon.profile_fit import _LIDS, _nose_gap, eye_shift, hinge_rotation


class ProfileFitTests(unittest.TestCase):
    width = 240

    def fixture(self, sign, dx=12, dy=16):
        # Foreshorten two disjoint openings about the near lens. The far
        # landmarks are unavailable, as they can be in a deep profile.
        self.lens = np.zeros((140, 241), np.float32)
        self.lens[30:111, 20:101] = self.lens[30:111, 140:221] = 1
        self.opacity = np.zeros_like(self.lens)
        self.frontal = np.eye(3)
        x = 60 if sign > 0 else 180
        self.transform = np.array([[.6, 0, .4*x], [0, 1, 0], [0, 0, 1]])
        self.iris = 468 if sign > 0 else 473
        self.lids = _LIDS[0 if sign > 0 else 1]
        self.front = SimpleNamespace(points=np.zeros((478, 3), np.float32))
        self.view = SimpleNamespace(points=np.zeros_like(self.front.points), angle=sign*60)
        self.front.points[self.iris, :2] = [x, 59]
        pupil = np.array([x + sign*dx, 59 + dy])
        self.view.points[self.iris, :2] = pupil
        t = np.arange(16) * np.pi/8
        self.view.points[self.lids, :2] = pupil + np.column_stack((-sign*9*np.cos(t), 5*np.sin(t)))

    def shift(self):
        return eye_shift(self.view, self.front, self.lens, self.opacity,
                         self.transform, self.frontal, self.width)

    def align(self, ear):
        sign = np.sign(self.view.angle)
        return hinge_rotation(self.view, np.array([120., 70.]), np.eye(2), self.width,
                              self.lens, self.opacity, self.frontal, self.frontal,
                              (120-sign*105, 46), (120+sign*105, 46), ear, .4)

    def test_hinge_follows_ear_on_both_turns_without_moving_saddle_or_stretching_rim(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                self.fixture(sign, dx=0, dy=0)
                ear = np.array([120-sign*222, 30])
                change = self.align(ear)
                self.assertIsNotNone(change)
                pivot = np.array([120., .4*(self.opacity.shape[0]-1), 1.])
                np.testing.assert_allclose(change @ pivot, pivot, atol=1e-6)
                linear = change[:2, :2]
                np.testing.assert_allclose(linear.T @ linear, np.eye(2), atol=1e-6)
                self.assertAlmostEqual(np.linalg.det(linear), 1)
                hinge = (change @ [120-sign*105, 46, 1])[:2]
                self.assertAlmostEqual((ear-hinge) @ linear[:, 1], 0, places=4)

    def test_missing_ear_small_bend_and_implausible_targets_keep_original_pose(self):
        self.fixture(-1, dx=0, dy=0)
        for ear in (None, [342, 42], [342, 142], [221, 30], [650, 30]):
            with self.subTest(ear=ear):
                self.assertIsNone(self.align(ear))

    def test_roll_is_limited_and_never_trades_lid_clearance_for_alignment(self):
        self.fixture(-1, dx=0, dy=0)
        change = self.align([342, 0])
        self.assertIsNotNone(change)
        self.assertLessEqual(abs(np.degrees(np.arctan2(change[1,0], change[0,0]))), 5.5)
        # The lower lid now grazes the bottom rim. Even a half turn would cover it.
        self.fixture(-1, dx=0, dy=45)
        self.assertIsNone(self.align([342, 30]))
        self.fixture(-1, dx=0, dy=0)
        self.view.points[self.iris, 0] = np.nan
        self.assertIsNone(self.align([342, 30]))

    def test_saddle_alignment_requires_a_sustained_gap_to_the_inner_rim(self):
        for sign in (-1,1):
            self.fixture(sign)
            view = self.view
            view.skin = np.zeros_like(self.lens)
            view.image = np.full((*self.lens.shape,3),115,np.uint8)
            self.opacity[40:112,120+sign*10] = 1
            def gap(dx=0):
                return _nose_gap(view,self.opacity,np.eye(3),.25,self.width,
                                 np.array([dx,0]))
            outside = sign*(np.arange(241)-120)>=6
            view.image[51:53,outside] = 255
            self.assertEqual(gap(),0)
            view.image[:,outside] = 255
            view.skin.fill(.85)
            self.assertEqual(gap(),0)
            view.skin[:,outside] = 0
            self.assertEqual(gap(),4)
            self.assertEqual(gap(-4*sign),0)
            self.opacity.fill(0)
            self.assertEqual(gap(),0)

    def test_visible_eye_drives_a_bounded_whole_pixel_shift_on_both_turns(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                self.fixture(sign)
                move = self.shift()
                self.assertGreater(sign*move[0], 0)
                self.assertGreater(move[1], 0)
                np.testing.assert_array_equal(move, np.rint(move))
                self.assertLessEqual(np.abs(move).max(), round(.018*self.width))

    def test_missing_or_unreliable_lid_keeps_the_nasal_fit(self):
        for bad_point in ((np.nan, 55), (0, 0)):
            with self.subTest(point=bad_point):
                self.fixture(1)
                self.view.points[self.lids[0], :2] = bad_point
                np.testing.assert_array_equal(self.shift(), [0, 0])

    def test_missing_reference_or_blocked_near_pupil_keeps_the_nasal_fit(self):
        self.fixture(-1)
        self.front.points[self.iris, :2] = 0
        np.testing.assert_array_equal(self.shift(), [0, 0])
        self.fixture(-1)
        # Hardware across the turned pupil, clear of the frontal pupil.
        self.opacity[72:79, 157:164] = 1
        np.testing.assert_array_equal(self.shift(), [0, 0])
        self.fixture(1)
        self.lens.fill(0)
        np.testing.assert_array_equal(self.shift(), [0, 0])

    def test_centring_yields_to_clearance_at_an_off_axis_lid_point(self):
        self.fixture(1, dx=8, dy=0)
        # An inset corner ends three pixels before this point. It leaves
        # both chords through the pupil unchanged.
        self.view.points[self.lids[0], :2] = [51, 51]
        unconstrained = self.shift()
        self.opacity[42:58, 20:41] = 1
        constrained = self.shift()

        def clearance(move):
            matrix = self.transform.copy()
            matrix[:2, 2] += move
            size = self.lens.shape[::-1]
            opening = ((cv.warpPerspective(self.lens, matrix, size) > .45) &
                       (cv.warpPerspective(self.opacity, matrix, size) < .35))
            distance = cv.distanceTransform(opening.astype(np.uint8), cv.DIST_L2, 5)
            x, y = np.rint(self.view.points[self.lids, :2]).astype(int).T
            return distance[y, x].min()

        self.assertGreaterEqual(clearance([0, 0]), .012*self.width)
        self.assertEqual(clearance(unconstrained), 0)
        self.assertGreaterEqual(clearance(constrained), .012*self.width)
