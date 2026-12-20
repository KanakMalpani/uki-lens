"""Single-selfie pose selection without a decoder or photographs."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tryon import deep
from tryon.face import Reject
from tryon.identity_pose import identity_retry, prefer_identity


def measured(angle=56., identity=.68, shape=.03, lids=.16, drift=.32,
             jaw=.032, detail=.17, mouth=.012):
    view = SimpleNamespace(angle=angle, identity=identity, jaw=jaw, detail=detail, mouth=mouth)
    return view, shape, lids, drift


class IdentityPoseTests(unittest.TestCase):
    def setUp(self):
        self.front = object()
        self.enterContext(patch.multiple(
            "tryon.identity_pose",
            jaw_error=lambda front, view: view.jaw,
            eye_detail_error=lambda front, view: view.detail,
            expression_error=lambda front, view: (view.mouth, 0.)))

    def test_no_extra_retry_or_change_to_ordinary_recovery(self):
        for target in (55, 57, 65):
            self.assertIsNone(identity_retry(self.front, measured(), target))
        for change in (dict(angle=-51.), dict(identity=.51), dict(drift=.16),
                       dict(jaw=.018), dict(mouth=0.), dict(detail=None)):
            with self.subTest(change=change):
                self.assertIsNone(identity_retry(self.front, measured(**change), 60))

    def test_joint_drift_uses_bounded_motion_in_both_directions(self):
        for sign in (1, -1):
            self.assertEqual(identity_retry(self.front, measured(angle=sign*52.4), 60), (57, .012))
            self.assertEqual(identity_retry(self.front, measured(angle=sign*57., drift=.40), 60),
                             (55, .017))
            self.assertEqual(identity_retry(self.front, measured(angle=sign*57., drift=None, lids=.25), 60),
                             (55, 0.))

    def test_unstable_proportions_and_expression_keep_the_camera_fixed(self):
        first = measured(shape=.07, mouth=.03, drift=.39, jaw=.05)
        self.assertEqual(identity_retry(self.front, first, 60), (60, .012))
        self.assertTrue(prefer_identity(
            self.front, first, measured(shape=.065, mouth=.032, drift=.23, jaw=.045), 60))

    def test_cached_first_pass_and_one_retry_keep_the_original_fallback(self):
        first = measured(angle=-52.4)[0]
        better = measured(angle=-49.6, jaw=.024)[0]
        worse = measured(angle=-49.6, mouth=.035)[0]
        for retry, expected in ((better, [better, first]), (worse, [first]),
                                (Reject("uncertain"), [first])):
            turn = Mock()
            with patch.multiple(deep, _display=Mock(side_effect=[first, retry]),
                                _shape_error=Mock(return_value=.03), eye_error=Mock(return_value=.16),
                                gaze_drift=Mock(side_effect=[.32, .12])):
                result = deep._profile_candidates(None, turn, {}, None, self.front, 1, 60,
                                                  initial="batch", identity=True)
            self.assertEqual(result, expected)
            turn.assert_called_once_with(57, gaze=.012)

    def test_near_limit_requires_a_small_change_and_visible_improvement(self):
        for sign in (1, -1):
            first = measured(angle=sign*52.4)
            other = measured(angle=sign*49.6, identity=.70, drift=.14, jaw=.026, detail=.10)
            self.assertTrue(prefer_identity(self.front, first, other, 60))
            self.assertFalse(prefer_identity(self.front, measured(angle=sign*52.8), other, 60))
            self.assertFalse(prefer_identity(self.front, first, measured(angle=sign*49.6), 60))
            self.assertFalse(prefer_identity(self.front, first, measured(angle=sign*49.4, drift=.12), 60))
            self.assertFalse(prefer_identity(self.front, first, measured(angle=-sign*52., drift=.12), 60))

    def test_reject_tradeoffs_even_for_large_gaze_or_similarity_gain(self):
        for change in (dict(jaw=.04), dict(jaw=0.), dict(detail=.21), dict(detail=None),
                       dict(mouth=.020), dict(mouth=0.), dict(lids=.23), dict(shape=.045),
                       dict(identity=.62), dict(identity=float("nan")), dict(drift=None),
                       dict(drift=-.20), dict(drift=.40)):
            with self.subTest(change=change):
                retry = measured(**(dict(angle=52., drift=.09, identity=.75) | change))
                self.assertFalse(prefer_identity(self.front, measured(), retry, 60))

    def test_jaw_and_expression_each_count_without_a_gaze_change(self):
        for change in (dict(jaw=.022), dict(mouth=.003)):
            self.assertTrue(prefer_identity(self.front, measured(), measured(**change), 60))
        self.assertFalse(prefer_identity(self.front, measured(), measured(jaw=.031, mouth=.011), 60))
