from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from eval.paired_decoder import check_pairs, paired_target, train
from eval.paired_faces import partition
from eval.native_decoder import projection_samples
from tryon.face import Reject


def samples():
    return [dict(id=str(i), person=str(i), split=split, front_hash="f"+str(i),
                 side_hash="s"+str(i), front_yaw=-5., side_yaw=48.)
            for i, split in enumerate(("train", "validation", "test"))]


class PairTests(unittest.TestCase):
    def test_folder_order_and_extra_direction_do_not_change_split(self):
        names = list(map(str, range(77)))
        result = partition(names)
        self.assertEqual(result, partition(names[::-1]+names[:10]))
        self.assertEqual(list(result.values()).count("train"), 49)

    def test_overlapping_photos_and_invalid_angles(self):
        check_pairs(samples())
        for field, value in (("person","0"), ("front_hash","s0"), ("side_hash","f2"),
                             ("side_yaw", 7.), ("front_yaw", -11.), ("side_yaw", np.nan)):
            rows = samples()
            rows[2][field] = value
            with self.assertRaises(ValueError):
                check_pairs(rows)

    def test_regional_loss_tracks_the_reference_not_its_pixel_location(self):
        mask = np.zeros((3, 512, 512), np.float32)
        for i in range(3):
            mask[i, 25:80, i*120+25:i*120+80] = 1.
        target, weights = paired_target(np.array([.1, .04, .01]), np.array([.04]*3), mask)
        np.testing.assert_allclose(target[50, [50,170,290]], [.5, 0, -.18], atol=1.e-5)
        self.assertEqual(weights.shape, (256,256))
        self.assertGreater(weights.sum(), 0)
        with self.assertRaises(Reject):
            paired_target(np.zeros(3), np.ones(3), mask)

    def test_training_does_not_open_evaluation_images(self):
        rows = samples()
        with patch("eval.paired_decoder.example", side_effect=Reject()) as load:
            with self.assertRaisesRegex(ValueError, "Insufficient"):
                train(None, None, Path("local"), rows)
            load.assert_called_once_with(None, None, Path("local/0.npz"), rows[0])

    def test_zero_paired_residual_produces_no_update(self):
        x = torch.randn(1,64,8,8)
        y = torch.randn(1,12,8,8)
        mask = np.ones((8,8))
        rng = np.random.default_rng(18)
        _, cross = projection_samples(x, y, mask, rng, gain_map=np.zeros((16,16)))
        self.assertEqual(cross.abs().max().item(), 0.)
        with self.assertRaises(ValueError):
            projection_samples(x, y, mask, rng, image=np.zeros((3,3,3)), gain_map=mask)
