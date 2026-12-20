"""Invariants of the optional local model experiment. No real weights or photos."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from eval import compare_portrait as audit
from eval.portrait_variant import calibrate, calibrate_detail, load_candidate
from tryon.face import Reject


class PortraitVariantTests(unittest.TestCase):
    def test_only_eye_depth_changes_and_neutral_positions_are_preserved(self):
        state = {"detector.fc_"+head+"."+name:torch.ones(shape)*value
                 for head,value in [("kp",-.12),("exp",.001)]
                 for name,shape in [("weight",(63,768)),("bias",(63,))]}
        original = {k:t.clone() for k,t in state.items()}
        variant = calibrate(state)
        for key in original:
            self.assertTrue(torch.equal(original[key], state[key]))
            rows = (variant[key]!=state[key]).reshape(63,-1).any(1).nonzero().flatten()
            self.assertEqual(rows.tolist(), [35,47])
        for suffix in ("weight","bias"):
            kp = "detector.fc_kp."+suffix
            exp = "detector.fc_exp."+suffix
            torch.testing.assert_close(variant[kp]+variant[exp], original[kp]+original[exp])

    def test_different_landmark_layout_is_rejected(self):
        with self.assertRaises(ValueError):
            calibrate({"detector.fc_kp.weight":torch.ones(64,768)})

    def test_decoder_residual_preserves_average_subpixel_filter(self):
        state = {"conv_img.0.weight":torch.linspace(-1,1,12*64*9).reshape(12,64,3,3),
                 "conv_img.0.bias":torch.linspace(-1,1,12)}
        modified = calibrate_detail(state)
        for key,tensor in state.items():
            self.assertFalse(torch.equal(tensor,modified[key]))
            torch.testing.assert_close(tensor.reshape(3,4,-1).mean(1),
                                       modified[key].reshape(3,4,-1).mean(1))

    def test_equal_values_in_different_dtype_are_not_verified(self):
        spec = (audit.LIVE, "motion_extractor.pth", lambda state: state, .05, "")
        original = {"weight": torch.zeros(1)}
        changed = {"weight": torch.zeros(1, dtype=torch.float64)}
        with patch("eval.portrait_variant._spec", return_value=spec), \
                patch("eval.portrait_variant._digest", return_value=audit.ASSETS[spec[1]][1]), \
                patch("torch.load", side_effect=[original, changed]):
            with self.assertRaisesRegex(ValueError, "Unexpected candidate"):
                load_candidate(None)

    def test_candidate_does_not_change_base_weights(self):
        base = SimpleNamespace(motion=torch.nn.Linear(2, 1), decode=torch.nn.Linear(2, 1))

        def edit(studio, *, detail):
            head = studio.decode if detail else studio.motion
            with torch.no_grad():
                head.weight.add_(1)

        for detail, key in ((False, "motion"), (True, "decode")):
            before = getattr(base, key).weight.detach().clone()
            with patch.object(audit, "load_candidate", side_effect=edit):
                candidate = audit.candidate_studio(base, detail=detail)
            torch.testing.assert_close(getattr(base, key).weight, before)
            torch.testing.assert_close(getattr(candidate, key).weight, before + 1)

    def test_missing_jaw_is_not_a_perfect_match_and_pose_is_signed(self):
        p = np.zeros((478, 3))
        p[152, 1] = 100
        view = SimpleNamespace(points=p, angle=-59., identity=.7)
        row = audit.metrics(view, view, 60)
        self.assertIsNone(row["jaw_error"])
        self.assertTrue(row["pose_ok"])
        self.assertFalse(audit.metrics(view, view, -60)["pose_ok"])

    def test_rejected_turn_does_not_hide_the_other_side(self):
        photo = np.zeros((8, 8, 3), np.uint8)
        front = SimpleNamespace(angle=0.)
        seen = []

        def prepare_profile(image, *, masks):
            self.assertIs(image, photo)
            def render(command):
                seen.append(command)
                return image
            return render

        studio = SimpleNamespace(prepare_profile=prepare_profile)
        vision = SimpleNamespace(studio=studio, prepare=lambda *a, **k: (photo, None, None, {}, None))
        with patch.object(audit, "read_photo", return_value=photo), \
                patch.object(audit, "yaw", return_value=0.), \
                patch.object(audit, "_display", side_effect=[front, front, Reject(), front, front]), \
                patch.object(audit, "metrics", return_value={"pose_ok": True}):
            rows = audit.compare(vision, studio, b"")
        self.assertEqual(seen, [60, 60, -60, -60])
        self.assertIn("rejected", rows[0]["candidate"])
        self.assertTrue(rows[1]["candidate"]["pose_ok"])
