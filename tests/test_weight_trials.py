"""Combined weight edits must remain independent and reproducible offline."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from eval.detail_head import apply_detail, detail_head, safe_detail
from eval.weight_trials import MOTION, _digest, export_motion, variant
from tryon.face import Portrait


class WeightTrialsTests(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(83)
        self.state = {f"detector.fc_{head}.{kind}": torch.randn(*shape, generator=gen)
                      for head in ("kp", "exp")
                      for kind, shape in (("weight", (63, 768)), ("bias", (63,)))}
        self.state["other"] = torch.ones(3)

    def test_edits_compose_without_changing_the_baseline(self):
        source = {k: v.clone() for k, v in self.state.items()}
        edited = variant(self.state, .03, -.01)
        reversed_order = variant(variant(self.state, 0., -.01), .03, 0.)
        for key, tensor in self.state.items():
            self.assertTrue(torch.equal(tensor, source[key]))
            self.assertTrue(torch.equal(edited[key], reversed_order[key]))
            if key != "other":
                rows = (edited[key] != tensor).reshape(63, -1).any(1).nonzero().flatten()
                self.assertEqual(rows.tolist(), [11, 14, 17, 33, 45])
        self.assertIs(edited["other"], self.state["other"])

    def test_export_is_reproducible_and_cannot_overwrite_a_checkpoint(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp) / "copy"
            restored = export_motion(self.state, folder, -.03, .01)
            expected = variant(self.state, -.03, .01)
            for k, v in expected.items():
                self.assertTrue(torch.equal(v, restored[k]))
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
            self.assertEqual(manifest["variant_sha256"], _digest(folder / MOTION))
            self.assertTrue((folder / "LICENSE-LivePortrait.txt").is_file())
            with self.assertRaises(FileExistsError):
                export_motion(self.state, folder, .03, .01)

    def test_eye_depth_does_not_change_the_frontal_sum_or_the_eye_span(self):
        state = variant(self.state, 0., .025, depth=True)
        for key in ("weight", "bias"):
            k, e = "detector.fc_kp." + key, "detector.fc_exp." + key
            torch.testing.assert_close(state[k] + state[e], self.state[k] + self.state[e])
            delta = state[k] - self.state[k]
            torch.testing.assert_close(delta[35], delta[47])
            self.assertEqual(delta.reshape(63, -1).any(1).nonzero().flatten().tolist(), [35, 47])

    def test_decoder_filter_matches_all_rgb_phases_in_the_interior(self):
        base = torch.nn.Conv2d(4, 12, 3, padding=1).double().eval()
        image = torch.randn(2, 4, 15, 18, dtype=torch.float64)
        before = F.pixel_shuffle(base(image), 2)
        gain = .45
        head = detail_head(base, gain)
        self.assertIs(detail_head(base, 0.), base)
        self.assertFalse(head.training)
        after = F.pixel_shuffle(head(image), 2)
        k = image.new_tensor([1, 4, 6, 4, 1]) / 16
        low = F.conv2d(before, (k[:, None] * k).expand(3, 1, 5, 5), groups=3)
        centre = before[:, :, 2:-2, 2:-2]
        torch.testing.assert_close(after[:, :, 2:-2, 2:-2], centre + gain*(centre - low))
        torch.testing.assert_close(F.pixel_shuffle(base(image), 2), before)
        for bad in (-.1, 1.2, float("nan")):
            with self.assertRaises(ValueError):
                detail_head(base, bad)

    def test_residual_excludes_hair_and_background_and_preserves_hue(self):
        base = np.zeros((64, 48, 3), np.uint8)
        base[:] = [50, 100, 125]
        base[::2] += 24
        original = base.copy()
        skin = np.ones((64, 48), np.float32)
        skin[:12] = 0
        hair = np.zeros_like(skin)
        hair[-12:] = 1
        view = Portrait(base, np.zeros((478, 3)), 55, .8, hair, skin)
        delta = np.full((64, 64), -20., np.float32)
        delta[::2] *= -1
        applied = apply_detail(view, delta)
        change = applied.image.astype(float) - original
        self.assertGreater(abs(change).max(), 0)
        self.assertLessEqual(abs(change).max(), 10)
        self.assertFalse(change[:12].any() or change[-12:].any())
        np.testing.assert_array_equal(change[..., 0], change[..., 1])
        np.testing.assert_array_equal(change[..., 1], change[..., 2])
        np.testing.assert_array_equal(base, original)
        self.assertIs(applied.points, view.points)
        np.testing.assert_array_equal(apply_detail(view, -delta).image, original)

    @patch("eval.detail_head.apply_detail")
    @patch("eval.weight_metrics.measure")
    def test_backoff_rejects_unstable_face_and_preserves_original_if_missing(self, measure, apply):
        source = object()
        good = dict(identity=.7, yaw=55., shape=.02, eye=.12, lid=.1,
                    jaw=.03, gaze=.14, expression=.01)
        invalid = [dict(good, jaw=.036), dict(good, eye=None),
                   dict(good, identity=.65), dict(good, expression=.03)]
        measure.side_effect = [good, *invalid]
        self.assertEqual(safe_detail(None, None, None, source, 1.), (source, 0.))
        measure.side_effect = [good, invalid[0], invalid[1], good, good]
        candidate, strength = safe_detail(None, None, None, source, 1.)
        self.assertIs(candidate, apply.return_value)
        self.assertEqual(strength, .5)
