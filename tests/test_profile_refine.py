"""Geometry-only checks for the optional pre-frame correction."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tryon.face import Portrait
from tryon.profile_refine import _field, _improved, refine_profile
from tryon.profile_texture import face_mesh, surface_detail


def portrait(angle):
    p = np.zeros((478, 3), np.float32)
    p[[10,152],:2] = [[256,120],[256,420]]
    p[[2,13,14,17],1] = [290,323,324,342]
    p[[33,133,468],:2] = [[140,210],[190,210],[165,210]]
    p[[263,362,473],:2] = [[370,210],[320,210],[345,210]]
    p[[161,160,159,158,157,388,387,386,385,384],1] = 201
    p[[163,144,145,153,154,390,373,374,380,381],1] = 219
    p[[470,472,475,477],1] = [200,220,200,220]
    p[[70,63,105,66,107,300,293,334,296,336],1] = 172
    if angle:
        p[468 if angle > 0 else 473,0] += np.sign(angle)*11
    return Portrait(np.zeros((640,512,3),np.uint8),p,angle,.8)


class ProfileRefinementTests(unittest.TestCase):
    @patch("tryon.profile_refine.eye_error", return_value=.1)
    @patch("tryon.profile_refine.eye_detail_error", return_value=.1)
    @patch("tryon.profile_refine.gaze_drift")
    @patch("tryon.profile_refine.expression_error")
    @patch("tryon.profile_refine.jaw_error")
    @patch("tryon.profile_refine.shape_error")
    def test_mouth_lift_requires_joint_gains_without_expression_loss(
            self, shape, jaw, expression, gaze, detail, lids):
        for face1, jaw1, mouth1, lid1, accept in (
            (.026, .026, .008, .10, True),
            (.029, .026, .008, .10, False),
            (.026, .029, .008, .10, False),
            (.026, .026, .011, .10, False),
            (.026, .026, .008, .13, False),
        ):
            shape.side_effect = [.03, face1]
            jaw.side_effect = [.03, jaw1]
            expression.side_effect = [(.01, 0), (mouth1, 0)]
            gaze.side_effect = [.25, .15]
            lids.side_effect = [.1, lid1]
            self.assertEqual(_improved(None, None, None, lift=True), accept)

    @patch("tryon.profile_texture._triangles", return_value=np.array([[4, 5, 6]]))
    def test_visible_detail_preserves_colour_eyes_lips_and_hair(self, triangles):
        source, view = portrait(0), portrait(55)
        source.image[::2] = 255
        view.image[:] = (60, 90, 130)
        view.skin = np.ones((640, 512), np.float32)
        view.hair = np.zeros_like(view.skin)
        view.hair[:, :80] = 1
        view.skin[:80] = 0
        for item in (source, view):
            item.points.fill(0)
            item.points[1, 0] = 260
            item.points[4:7, :2] = [[20, 20], [400, 20], [20, 400]]
            for y, edges in [(110, face_mesh.FACEMESH_RIGHT_EYE),
                             (180, face_mesh.FACEMESH_LIPS)]:
                indices = sorted({i for edge in edges for i in edge})
                item.points[indices, :2] = [110, y]
                item.points[indices[:3], :2] = [[90, y-10], [130, y-10], [110, y+15]]
        result = surface_detail(source, view)
        delta = result.astype(int) - view.image
        self.assertGreater(np.abs(delta[130:160, 140:160]).mean(), 2)
        self.assertLessEqual(np.abs(delta).max(), 10)
        self.assertLess(abs(delta.mean()), .1)
        np.testing.assert_array_equal(delta[:, :, 0], delta[:, :, 2])
        for region in (delta[:80], delta[:, :80], delta[110, 110], delta[180, 110]):
            self.assertFalse(region.any())

    def test_near_eye_only_and_no_motion_for_real_side_reference(self):
        source = portrait(0)
        for angle, x in [(55,176),(-55,334)]:
            view = portrait(angle)
            mx, my = _field(source,view,single=True)
            self.assertGreater((mx[210,x] - x) * np.sign(angle), 1)
            self.assertEqual(my[210,x],210)
            self.assertEqual(mx[210,510-x],510-x)
            np.testing.assert_array_equal(mx[325],np.arange(512))
            self.assertIsNone(_field(source,view,single=False))
            view.points[468 if angle > 0 else 473,0] = np.nan
            self.assertIsNone(_field(source,view,single=True))

    def test_no_correction_for_matching_or_unresolved_eyes(self):
        source, view = portrait(0), portrait(55)
        view.points[468] = source.points[468]
        self.assertIsNone(_field(source,view,single=True))
        view.points[468,0] += 11
        source.points[468,0] = 185
        self.assertIsNone(_field(source,view,single=True))

    @patch("tryon.profile_refine.jaw_shift",return_value=.04)
    @patch("tryon.profile_refine.jaw_error",return_value=.025)
    def test_chin_adjustment_is_bounded_and_local(self, error, shift):
        source, view = portrait(0), portrait(55)
        view.points[132] = [100,320,-30]
        mx, my = _field(source,view,single=False)
        self.assertLess(my[420,256],420)
        self.assertLess(np.max(np.abs(my - np.arange(640)[:,None])),11)
        np.testing.assert_array_equal(my[:,256][:310],np.arange(310))
        np.testing.assert_array_equal(mx[600],np.arange(512))

    @patch("tryon.profile_refine._improved",return_value=True)
    @patch("tryon.profile_refine.yaw",return_value=55)
    def test_reject_unverified_likeness_and_keep_fit_anchors(self, yaw, improved):
        source, view = portrait(0), portrait(55)
        vision = Mock()
        for score in (.6, np.nan, .8):
            vision.landmarks.side_effect = [source.points,view.points,view.points]
            vision.feature.return_value = np.array([score])
            vision.feature.side_effect = [np.array([.8]),np.array([score]),np.array([score])]
            result = refine_profile(vision,np.ones(1),source,view,single=True)
            if score == .8:
                self.assertIs(result.points,view.points)
                self.assertIsNot(result.image,view.image)
            else:
                self.assertIsNone(result)
