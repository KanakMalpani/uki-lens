"""Check request-local feature reuse and render parity without model weights."""
import unittest
import weakref
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from tryon.studio import Studio


class CountingStudio(Studio):
    def __init__(self):
        self.device = "cpu"
        self.calls = Counter()

    def motion(self, tensor):
        self.calls["motion"] += 1
        angles = torch.zeros(1, 66)
        return dict(pitch=angles, yaw=angles, roll=angles, kp=torch.tensor([[0., 0., 1.]]),
                    exp=torch.zeros(1, 3), scale=torch.ones(1), t=torch.zeros(1, 3))

    def appearance(self, tensor):
        self.calls["appearance"] += 1
        features = tensor[:, :, None, :4, :4].clone()
        self.last_features = weakref.ref(features)
        return features

    def warp(self, features, driving, source):
        self.calls["warp"] += 1
        # Include both the input color and turn direction in the output.
        offset = (driving - source)[:, 0, 0].reshape(-1, 1, 1, 1)
        return {"out": features[:, :, 0] + offset * .25}

    def decode(self, output):
        self.calls["decode"] += 1
        return output


class StudioReuseTests(unittest.TestCase):
    def setUp(self):
        self.studio = CountingStudio()
        self.image = np.full((32, 32, 3), 128, np.uint8)

    def test_sequential_sides_and_retries_share_only_the_source(self):
        render = self.studio.prepare_profile(self.image)
        commands = (60, 57, -60, -55, -65)
        images = [render(a) for a in commands]
        self.assertEqual(self.studio.calls, dict(motion=1, appearance=1, warp=5, decode=5))
        self.assertFalse(np.array_equal(images[0], images[2]))
        for a, image in zip(commands, images):
            expected = self.studio.turns(self.image, True, profile_targets=[a])[1]
            np.testing.assert_array_equal(image, expected)

    def test_batch_and_individual_retry_reuse_the_same_encoding(self):
        render = self.studio.prepare_profile(self.image)
        pair = render([60, -60])
        retry = render(-57)
        self.assertEqual(self.studio.calls, dict(motion=1, appearance=1, warp=2, decode=2))
        expected = self.studio.turns(self.image, True, profile_targets=[60, -60])
        self.assertIs(expected[0], self.image)
        np.testing.assert_array_equal(pair, expected[1:])
        np.testing.assert_array_equal(retry, render((-57,))[0])
        for invalid in (24, 61, [], [60, 40], [55, -55, 60]):
            with self.assertRaises(ValueError):
                render(invalid)

    def test_shoulder_patch_preserves_pose_and_face_across_pair_and_retry(self):
        image = np.full((640, 640, 3), 128, np.uint8)
        image[:, :100] = 255
        image[480:, 100:] = 51
        bg = np.zeros((640, 640), np.float32)
        bg[:, :100] = 1
        cloth = np.zeros_like(bg)
        masks = SimpleNamespace(source=image, masks=[
            SimpleNamespace(numpy_view=lambda: bg), None, None, None,
            SimpleNamespace(numpy_view=lambda: cloth)])
        seen = []

        class Probe(CountingStudio):
            # Let one corner influence both the motion and *every* feature
            # cell so a full re-encode would visibly alter the face too.
            def motion(self, tensor):
                result = super().motion(tensor)
                result["t"][0, 0] = tensor[0, 0, -1, 0]
                return result

            def appearance(self, tensor):
                self.calls["appearance"] += 1
                return tensor[:, :, None, -1:, :1].expand(-1, -1, 1, 64, 64)

            def warp(self, features, driving, source):
                seen.append((features, source))
                return super().warp(features, driving, source)

        studio = Probe()
        studio.prepare_profile(image, masks=masks)
        self.assertEqual(studio.calls, dict(motion=1, appearance=1))
        studio.calls.clear()
        cloth[480:, 100:] = 1
        render = studio.prepare_profile(image, masks=masks)
        render([60, -60])
        render(-57)
        self.assertEqual(studio.calls, dict(motion=1, appearance=2, warp=2, decode=2))
        (pair, original), (retry, retry_original) = seen
        self.assertEqual(pair.shape[0], 2)
        torch.testing.assert_close(original[:, 0, 0], torch.ones(2))
        torch.testing.assert_close(retry_original, original[:1])
        torch.testing.assert_close(pair[..., -1, 0], torch.full((2, 3, 1), 51/255))
        self.assertTrue(torch.all(pair[..., 10:45, 20:44] == 1))
        torch.testing.assert_close(pair, retry.expand_as(pair))
        self.assertEqual(pair.data_ptr(), retry.data_ptr())

    def test_independent_sources_and_no_retention(self):
        photo = weakref.ref(self.image)
        first = self.studio.prepare_profile(self.image)
        features = self.studio.last_features
        del self.image
        self.assertIsNone(photo())
        second = self.studio.prepare_profile(np.full((32, 32, 3), 64, np.uint8))
        self.assertFalse(np.array_equal(first(60), second(60)))
        self.assertEqual(self.studio.calls["appearance"], 2)
        del first
        self.assertIsNone(features())
        self.assertIsNotNone(self.studio.last_features())

    def test_expression_retry_only_changes_driving_eye_controls(self):
        motion = self.studio.motion
        def full_pose(tensor):
            m = motion(tensor)
            m.update(kp=torch.zeros(1,63),exp=torch.zeros(1,63))
            return m
        self.studio.motion = full_pose
        seen = []
        warp = self.studio.warp
        def capture(features, driving, original):
            seen.append((driving-original).clone())
            return warp(features, driving, original)
        self.studio.warp = capture
        render = self.studio.prepare_profile(self.image)
        render([60,-60],gaze=.015)
        render(60)
        self.assertEqual(torch.count_nonzero(seen[0]),4)
        torch.testing.assert_close(seen[0][:,[11,15],0],torch.tensor([[.015,.015],[-.015,-.015]]))
        self.assertEqual(torch.count_nonzero(seen[1]),0)
        for value in (-.01, .018, float('nan')):
            with self.assertRaises(ValueError):
                render(60,gaze=value)
