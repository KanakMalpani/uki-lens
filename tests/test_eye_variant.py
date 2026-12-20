"""Synthetic motion heads only. No checkpoints or images required."""
import math
import unittest

import torch

from eval.eye_variant import STRENGTHS, calibrate
from tryon.studio import rotation


def heads():
    rng = torch.Generator().manual_seed(123)
    return {f"detector.fc_{head}.{suffix}": torch.randn(shape, generator=rng) * .01
            for head in ("kp", "exp")
            for suffix, shape in (("weight", (63, 768)), ("bias", (63,)))}


class EyeVariantTests(unittest.TestCase):
    def test_only_eye_x_changes_and_base_is_reusable(self):
        base = heads()
        base["detector.fc_yaw.bias"] = torch.ones(66)
        original = {k: v.clone() for k, v in base.items()}
        for strength in (*STRENGTHS, 0.):
            edited = calibrate(base, strength)
            restored = calibrate(edited, -strength)
            for key, before in original.items():
                self.assertTrue(torch.equal(base[key], before))
                changed = (edited[key] != before).reshape(len(before), -1).any(1)
                expected = [33, 45] if strength and "yaw" not in key else []
                self.assertEqual(changed.nonzero().flatten().tolist(), expected)
                torch.testing.assert_close(restored[key], before, atol=1e-8, rtol=1e-6)

    def test_turns_change_foreshortening_symmetrically(self):
        base = heads()
        features = torch.linspace(-1., 1., 768)
        rotations = torch.tensor([rotation(0, yaw, 0) for yaw in (0, -60, 60)])

        def project(state):
            def eyes(head):
                prefix = f"detector.fc_{head}."
                out = state[prefix + "weight"] @ features + state[prefix + "bias"]
                return out.reshape(21, 3)[[11, 15]]

            kp = eyes("kp")
            return kp @ rotations + eyes("exp"), kp[0, 0] - kp[1, 0]

        baseline, span = project(base)
        self.assertGreater(abs(span), 1e-3)
        for strength in STRENGTHS:
            result, _ = project(calibrate(base, strength))
            torch.testing.assert_close(result[0], baseline[0])
            torch.testing.assert_close(result.mean(1), baseline.mean(1))
            # Change in projected separation is (scale - 1) * span * (cos(yaw) - 1).
            dx = result[1:, :, 0] - baseline[1:, :, 0]
            expected = math.expm1(-strength) * span * (-.5)
            torch.testing.assert_close(dx[:, 0] - dx[:, 1], expected.expand(2),
                                       rtol=1e-4, atol=2e-7)

    def test_strength_and_layout_guards(self):
        base = heads()
        for invalid in (math.nan, math.inf, -.021, .021):
            with self.assertRaises(ValueError):
                calibrate(base, invalid)
        base["detector.fc_exp.bias"] = torch.zeros(64)
        with self.assertRaises(ValueError):
            calibrate(base, .01)
