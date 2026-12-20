from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from eval.detail_head import safe_detail
from eval.kaggle_faces import split_people
from eval.native_compare import observe, source_metrics, validate_state
from eval.native_decoder import KERNEL, check_groups, edited, fit, solve
from eval.weight_trials import render_case
from tryon import deep
from tryon.face import Reject


def groups():
    return [dict(id=str(i), split=s, person=i, digest=str(i))
            for i, s in enumerate(("train", "validation", "test"))]


class PortraitTrainingTests(unittest.TestCase):
    def test_split_stable_by_person(self):
        people = [str(i) for i in range(135)]
        assignments = split_people(people)
        self.assertEqual(assignments, split_people(people[::-1] + people))
        self.assertEqual(list(assignments.values()).count("test"), 25)
        self.assertEqual(list(assignments.values()).count("validation"), 18)

    def test_refuse_shared_people_and_images(self):
        check_groups(groups())
        for key in ("person", "digest"):
            rows = groups()
            rows[2][key] = rows[0][key]
            with self.assertRaises(ValueError):
                check_groups(rows)
        with self.assertRaises(ValueError):
            check_groups(groups()[:-1])

    def test_fit_reads_only_train_and_conserves_spatial_moments(self):
        with patch("eval.native_decoder.samples") as sample, patch("numpy.load") as load:
            sample.return_value = (torch.eye(384).double(), torch.ones(384, 4).double() * .01)
            correction = fit(None, Path("faces"), groups(), .14)
            load.assert_called_once_with(Path("faces/0.npz"), allow_pickle=False)
            sample.assert_called_once()
        self.assertEqual(correction.shape, (12, 64, 3, 3))
        self.assertTrue(torch.equal(correction[:4], correction[4:8]))
        self.assertTrue(torch.equal(correction[:4], correction[8:]))
        y, x = torch.meshgrid(torch.arange(-1., 2.), torch.arange(-1., 2.), indexing="ij")
        for plane in (1, x, y):
            self.assertLess((correction * plane).sum((-1, -2)).abs().max().item(), 1e-6)
        base = torch.full_like(correction, .1)
        result = edited(base, correction, .5)
        self.assertTrue((base == .1).all())
        validate_state({KERNEL: base}, {KERNEL: result})

    def test_reject_invalid_training_or_mutation(self):
        with self.assertRaises(ValueError):
            solve(torch.zeros(384, 384), torch.zeros(384, 4))
        zeros = torch.zeros(12, 64, 3, 3)
        original = {KERNEL: zeros, "fixed": torch.tensor(2.)}
        delta = zeros.clone()
        delta[:, 0, 1] = torch.tensor([1., -2., 1.])
        validate_state(original, {**original, KERNEL: delta})
        for invalid in (zeros, delta * torch.nan, delta + 1, delta[:4],
                        delta.roll(1, dims=-1), delta * torch.arange(12)[:, None, None, None]):
            with self.assertRaises(ValueError):
                validate_state(original, {**original, KERNEL: invalid})
        with self.assertRaises(ValueError):
            validate_state(original, {KERNEL: delta, "fixed": torch.tensor(3.)})
        with self.assertRaises(ValueError):
            edited(zeros, delta, 1.1)

    def test_same_pose_measurement_detects_loss(self):
        rng = np.random.default_rng(42)
        face = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        mask = np.ones((256, 256), np.float32)
        same = source_metrics(face, face, mask)
        self.assertEqual(same["fine_rmse"], 0)
        self.assertAlmostEqual(same["detail_ratio"], 1.)
        smooth = source_metrics(face, np.full_like(face, 128), mask)
        self.assertGreater(smooth["fine_rmse"], 0.)
        self.assertLess(smooth["detail_ratio"], .01)

    def test_rejection_kept_in_cost_and_denominator(self):
        def rejected(*args, **kwargs):
            raise Reject("No usable sides")
        engine = SimpleNamespace(deep_turn=rejected, hourly=1.861)
        with patch("eval.native_compare.render_case", side_effect=lambda e, *a, **kw: e.deep_turn()):
            result = observe(engine, "pid", b"", None)
        self.assertFalse(result["complete"])
        self.assertEqual(result["views"], [{}, {}])
        self.assertEqual(result["message"], "No usable sides")
        self.assertGreater(result["wall_paise"], 0)
        self.assertIs(engine.deep_turn, rejected)

    @patch("eval.detail_head.apply_detail")
    @patch("eval.weight_metrics.measure")
    def test_skip_weaker_candidates_only_when_unbeatable(self, measure, apply):
        good = dict(identity=.7, yaw=55., shape=.02, eye=.12, lid=.1,
                    jaw=.03, gaze=.14, expression=.01)
        measure.return_value = good
        _, strength = safe_detail(None, None, None, object(), 1.)
        self.assertEqual(strength, 1.)
        self.assertEqual(apply.call_count, 1)
        measure.side_effect = [good, dict(good, eye=.13), good]
        _, strength = safe_detail(None, None, None, object(), 1.)
        self.assertEqual(strength, .75)
        self.assertEqual(apply.call_count, 3)

    def test_rejected_detail_retries_original_without_bypassing_projection(self):
        from tempfile import TemporaryDirectory

        base, tuned = SimpleNamespace(angle=55.), SimpleNamespace(angle=55.)
        def preview(*args, **kwargs):
            result = deep._project(None, None, base, None, None, None)
            self.assertEqual(result, "verified")
            return dict(complete=False, seconds=1., loaded_paise=7., front={}, views=[])
        engine = SimpleNamespace(vision=SimpleNamespace(studio=None), deep_turn=preview)
        context = nullcontext(lambda *args: (tuned, .75))
        with (TemporaryDirectory() as folder, patch("eval.weight_trials.capture_detail", return_value=context),
              patch.object(deep, "_project", side_effect=[Reject("unstable"), "verified"]) as project):
            render_case(engine, "pid", b"", Path(folder)/"result", detail=object(), adaptive=True)
            self.assertEqual([call.args[2] for call in project.call_args_list], [tuned, base])
            self.assertIs(project.call_args_list[1].args[2], base)
