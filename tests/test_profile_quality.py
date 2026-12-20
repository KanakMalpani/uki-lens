"""Exercise the optional profile quality checks without a model or photographs."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from tryon.deep import _fit_reference, _profile_candidates, _shape_error, preview
from tryon.face import Portrait, Reject, yaw


def pose(angle=0, similarity=.78, chin=420):
    p = np.zeros((478,3),np.float32)
    p[[10,152,2,13,14],1] = [100,chin,292,335,339]
    p[[33,133,263,362],1] = 222
    return SimpleNamespace(points=p,angle=angle,identity=similarity)


class ProfileQualityTests(unittest.TestCase):
    def candidates(self, *results, sign=1, **kwargs):
        self.vision = Mock()
        self.turn = Mock(return_value="generated")
        with patch("tryon.deep._display",side_effect=results):
            return _profile_candidates(self.vision,self.turn,{},None,pose(),sign,60,**kwargs)

    def test_measurement_ignores_crop_scale_and_hidden_eye(self):
        right = pose(-60)
        right.points[33,1] = -50
        right.points[:,1] = right.points[:,1]*.8+14
        self.assertAlmostEqual(_shape_error(pose(),right),0,places=5)
        self.assertGreater(_shape_error(pose(),pose(60,chin=510)),.115)

    def test_good_turn_stays_single_pass_and_can_reuse_gpu_batch(self):
        q = pose(58)
        self.assertEqual(self.candidates(q,sign=-1,initial='batch'),[q])
        self.turn.assert_not_called()

    def test_eye_retry_keeps_the_same_pose_and_verified_fallback(self):
        first, second = pose(-60,.7), pose(-59,.71)
        with patch("tryon.deep.gaze_drift",side_effect=[.40,.14]):
            self.assertEqual(self.candidates(first,second,initial="batch"), [second,first])
        self.turn.assert_called_once_with(60,gaze=.017)
        for drift, score in ((-.15,.74),(.18,.59),(.48,.78),(None,.76)):
            with patch("tryon.deep.gaze_drift",side_effect=[.40,drift]):
                self.assertEqual(self.candidates(first,pose(-59,score)),[first])
        with patch("tryon.deep.gaze_drift",return_value=.40):
            self.assertEqual(self.candidates(first,single=False),[first])
        self.turn.assert_called_once_with(60)

    def test_better_eye_opening_can_win_without_sacrificing_likeness(self):
        first, second = pose(-59,.69), pose(-56,.69)
        with patch("tryon.deep.eye_error",side_effect=[.26,.13]):
            self.assertEqual(self.candidates(first,second),[second,first])
        with patch("tryon.deep.eye_error",side_effect=[.26,.13]):
            self.assertEqual(self.candidates(first,pose(-56,.60)),[first])

    def test_joint_expression_and_gaze_drift_use_one_gentler_retry(self):
        first, second = pose(-58,.7), pose(-55,.71)
        with patch("tryon.deep.gaze_drift",side_effect=[.40,.14]), \
                patch("tryon.deep.expression_error",return_value=(.014,.013)):
            self.assertEqual(self.candidates(first,second,initial="batch"),[second,first])
        self.turn.assert_called_once_with(57,gaze=.017)

    def test_eased_turn_cannot_trade_expression_for_gaze_or_add_a_third_render(self):
        first, second = pose(-58,.7), pose(-55,.71)
        for retry in (second,Reject("Uncertain")):
            with patch("tryon.deep.gaze_drift",side_effect=[.40,.14]), \
                    patch("tryon.deep.expression_error",side_effect=[(.014,.013),(.014,.013),(.029,.022)]):
                self.assertEqual(self.candidates(first,retry,initial="batch"),[first])
            self.turn.assert_called_once_with(57,gaze=.017)

    def test_low_similarity_still_has_an_independent_pose_retry(self):
        first, better = pose(58,.5), pose(55,.6)
        for rejected in (Reject("Uncertain"),pose(55,.49)):
            with patch("tryon.deep.gaze_drift",return_value=.25):
                self.assertEqual(self.candidates(first,rejected,better,sign=-1),[better,first])
            self.assertEqual(self.turn.call_args_list,[call(-60),call(-57,gaze=.012),call(-57)])

    def test_warped_chin_retries_from_original_and_never_returns_deformed_result(self):
        good = pose(-54)
        self.assertEqual(self.candidates(pose(-61,chin=510),good),[good])
        self.assertEqual(self.turn.call_args_list,[call(60),call(55)])
        with self.assertRaises(Reject):
            self.candidates(pose(-60,chin=510),pose(-55,chin=510))

    def test_weak_turn_only_replaced_by_material_gain_at_a_valid_angle(self):
        first = pose(-57,.56)
        better = pose(-54,.68)
        self.assertEqual(self.candidates(first,better),[better,first])
        for alternative in (pose(-54,.57),pose(-48,.70),pose(54,.70),Reject("No face")):
            self.assertEqual(self.candidates(first,alternative),[first])

    def test_retries_stay_within_range_and_use_same_photo(self):
        for failure, command in [(Reject("Uncertain"),55),(pose(42),65)]:
            better = pose(58)
            self.assertEqual(self.candidates(failure,better,sign=-1),[better])
            self.turn.assert_called_with(-command)

    def test_fit_uses_landmarks_only_without_changing_pixels_or_source_points(self):
        for angle in (-15,12):
            p = pose().points
            p[454] = [200*np.cos(np.deg2rad(angle)),0,200*np.sin(np.deg2rad(angle))]
            view = Portrait(np.zeros((3,3,3)),p,yaw(p),.9)
            original = p.copy()
            ref = _fit_reference(view)
            self.assertIs(ref.image,view.image)
            np.testing.assert_array_equal(view.points,original)
            self.assertAlmostEqual(yaw(ref.points),0,places=4)
            self.assertAlmostEqual(ref.points[454,0],200,places=4)

    @patch("tryon.deep.read_photo")
    @patch("tryon.deep.yaw")
    def test_retake_before_generation_only_for_misaligned_front(self, angle, read):
        engine = Mock()
        engine.vision.prepare.return_value = ("pixels",None,None,{},"masks")
        for sides in (None,{"left":b"l","right":b"r"}):
            for angle.return_value in (-30,15.1):
                with self.assertRaises(Reject) as err:
                    preview(engine,b"f","1",60,sides)
                self.assertEqual((err.exception.code,err.exception.slot),("align_front","front"))
        engine.vision.studio.turns.assert_not_called()
        for angle.return_value in (-15,15):
            with patch("tryon.deep._display",side_effect=Reject("accepted pose")) as display:
                with self.assertRaisesRegex(Reject,"accepted pose"):
                    preview(engine,b"f","1",60,None)
                display.assert_called_once_with(engine.vision,"pixels",None,{},False,masks="masks")
        engine.vision.studio.turns.assert_not_called()
