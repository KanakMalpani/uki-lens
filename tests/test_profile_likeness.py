"""Synthetic landmarks only. Keep asymmetric eyes so side swaps are visible."""
import unittest
from types import SimpleNamespace

import numpy as np

from tryon.face import Reject
from tryon.profile_likeness import eye_detail_error, eye_error, gaze_drift, shape_error


def portrait(angle=0):
    points = np.zeros((478, 3), np.float32)
    points[[10, 152, 2, 13, 14], 1] = [100, 400, 280, 316, 320]
    points[[33, 133, 263, 362], 1] = [210, 210, 216, 216]
    points[[33, 133, 263, 362], 0] = [115, 165, 285, 235]
    points[[161, 160, 159, 158, 157], 1] = [204, 201, 200, 201, 204]
    points[[163, 144, 145, 153, 154], 1] = [214, 217, 218, 217, 214]
    points[[388, 387, 386, 385, 384], 1] = [212, 210, 209, 210, 212]
    points[[390, 373, 374, 380, 381], 1] = [218, 220, 221, 220, 218]
    points[[470, 472, 475, 477], :2] = [[140, 199], [140, 219], [260, 207], [260, 225]]
    points[[70, 63, 105, 66, 107], 1] = [183, 176, 170, 171, 174]
    points[[300, 293, 334, 296, 336], 1] = [185, 181, 174, 176, 182]
    return SimpleNamespace(points=points, angle=angle)


class ProfileLikenessTests(unittest.TestCase):
    def test_eye_detail_follows_head_rotation_and_ignores_horizontal_gaze(self):
        for angle in (-60, 60):
            view = portrait(angle)
            view.points[[470, 472, 475, 477], 0] += 10
            for plane, degrees in [([0, 2], angle), ([1, 2], 12), ([0, 1], -8)]:
                c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
                view.points[:, plane] = view.points[:, plane] @ [[c, s], [-s, c]]
            view.points = view.points * .85 + [50, 100, 0]
            self.assertAlmostEqual(eye_detail_error(portrait(), view), 0., places=5)

    def test_eye_detail_only_scores_visible_lids_iris_and_brow(self):
        for angle, groups in [(60, ([160, 159, 158], [470, 472], [63, 105, 66])),
                              (-60, ([387, 386, 385], [475, 477], [293, 334, 296]))]:
            for indices in groups:
                view = portrait(angle)
                view.points[indices, 1] += 5
                self.assertGreater(eye_detail_error(portrait(), view), .02)
                view.angle *= -1
                self.assertEqual(eye_detail_error(portrait(), view), 0.)

    def test_eye_detail_distinguishes_unresolved_mesh_from_perfect_match(self):
        view = portrait(60)
        view.points[[159, 105], 1] += 30
        self.assertEqual(eye_detail_error(portrait(), view), 0.)
        view.points[470, 1] = np.nan
        self.assertIsNone(eye_detail_error(portrait(), view))
        view.points = view.points[:468]
        self.assertIsNone(eye_detail_error(portrait(), view))

    def test_nasal_gaze_is_measured_in_both_directions_only_for_clear_inputs(self):
        a = portrait()
        a.points[[468,473],:2] = [[140,210],[260,216]]
        for direction, iris, x, y in ((60,468,157,210),(-60,473,243,216)):
            b = portrait(direction)
            b.points[iris,:2] = [x,y]
            self.assertAlmostEqual(gaze_drift(a,b),.34)
            self.assertIsNone(gaze_drift(b,b))
            b.points[:,0] *= .2
            self.assertIsNone(gaze_drift(a,b))

    def test_yaw_crop_and_gaze_do_not_change_lid_measurements(self):
        for angle in (-60, 60):
            view = portrait(angle)
            p = view.points
            p[:, 0] *= .5
            p[:, 2] = p[:, 0] * np.sqrt(3)
            p *= .75
            p[:, 1] += 30
            p[[468, 473]] = -1
            self.assertAlmostEqual(eye_error(portrait(), view), 0.)
            self.assertAlmostEqual(shape_error(portrait(), view), 0.)

    def test_both_directions_measure_only_the_same_near_eye(self):
        for sign, ids in [(1, [161, 160, 159, 158, 157]), (-1, [388, 387, 386, 385, 384])]:
            view = portrait(60 * sign)
            view.points[ids, 1] += 5
            self.assertGreater(eye_error(portrait(-5 * sign), view), .25)
            self.assertEqual(shape_error(portrait(), view), 0.)
            view.angle *= -1
            self.assertEqual(eye_error(portrait(), view), 0.)

    def test_detects_contour_shift_even_when_aperture_is_constant(self):
        view = portrait(60)
        view.points[[161, 160, 159, 158, 157, 163, 144, 145, 153, 154], 1] += 3
        self.assertAlmostEqual(eye_error(portrait(), view), 3/16, places=6)

    def test_single_outlier_missing_reference_and_extreme_deformation(self):
        view = portrait(-60)
        view.points[386, 1] = 0
        self.assertEqual(eye_error(portrait(), view), 0.)
        view.points[[388, 387, 386, 385, 384], 1] = 150
        self.assertEqual(eye_error(portrait(), view), 1.)
        front = portrait()
        front.points[[388, 387, 386, 385, 384, 390, 373, 374, 380, 381], 1] = 216
        self.assertEqual(eye_error(front, view), 0.)

    def test_vertical_proportion_check_still_rejects_invalid_meshes(self):
        view = portrait(-60)
        view.points[33, 1] = 0
        self.assertEqual(shape_error(portrait(), view), 0.)
        view.points[2, 1] += 45
        self.assertAlmostEqual(shape_error(portrait(), view), .15, places=6)
        for index, value in [(2, np.nan), (152, 100)]:
            view = portrait(-60)
            view.points[index, 1] = value
            with self.assertRaises(Reject):
                shape_error(portrait(), view)
