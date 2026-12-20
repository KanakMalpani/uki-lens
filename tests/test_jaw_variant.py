"""Check the local motion experiment with synthetic heads only."""
import unittest

import torch

from eval.jaw_variant import STRENGTHS, calibrate
from tryon.studio import rotation


def _state():
    state = {"detector.fc_scale.bias": torch.ones(1)}
    for head, scale in (("kp", .2), ("exp", -.01)):
        prefix = "detector.fc_" + head
        state[prefix + ".weight"] = torch.linspace(-scale, scale, 63 * 768).view(63, 768)
        state[prefix + ".bias"] = torch.linspace(scale, 2 * scale, 63)
    return state


class JawVariantTests(unittest.TestCase):
    def test_only_lower_depth_rows_change_and_original_is_reusable(self):
        state = _state()
        original = {key: value.clone() for key, value in state.items()}
        for strength in (0., *STRENGTHS):
            variant = calibrate(state, strength)
            self.assertEqual(variant.keys(), original.keys())
            for key, value in original.items():
                self.assertTrue(torch.equal(state[key], value))
                if key == "detector.fc_scale.bias":
                    self.assertTrue(torch.equal(variant[key], value))
                    continue
                changed = (variant[key] != value).reshape(63, -1).any(1)
                self.assertEqual(changed.nonzero().flatten().tolist(),
                                 [11, 14, 17] if strength else [])

    def test_signed_transfer_matches_both_turns_and_preserves_neutral_pose(self):
        state = _state()
        features = torch.linspace(-.01, .02, 768)

        def project(weights, head):
            prefix = "detector.fc_" + head
            output = weights[prefix + ".weight"] @ features + weights[prefix + ".bias"]
            return output.view(21, 3)

        kp, exp = project(state, "kp"), project(state, "exp")
        for strength in STRENGTHS:
            variant = calibrate(state, strength)
            edited_kp, edited_exp = project(variant, "kp"), project(variant, "exp")
            delta = torch.zeros_like(kp)
            delta[3:6, 2] = strength * kp[3:6, 2]
            for angle in (0, 60, -60):
                matrix = torch.tensor(rotation(0, angle, 0))
                change = (edited_kp @ matrix + edited_exp) - (kp @ matrix + exp)
                torch.testing.assert_close(change, delta @ (torch.eye(3) - matrix))

    def test_unsafe_strength_or_incompatible_checkpoint_is_rejected(self):
        state = _state()
        for strength in (-.061, .061, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                calibrate(state, strength)
        state["detector.fc_exp.bias"] = torch.zeros(64)
        with self.assertRaises(ValueError):
            calibrate(state, .03)
