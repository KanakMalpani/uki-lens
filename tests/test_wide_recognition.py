import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np

from eval.wide_compare import refine_view
from tryon.face import Portrait


class WideRecognitionTests(unittest.TestCase):
    def test_geometry_and_lip_rejects_skip_recognition_then_check_both_alignments(self):
        base = Portrait(np.zeros((4, 4, 3), np.uint8), object(), -55., .75)
        corrected = replace(base, image=base.image + 5)
        strong = replace(base, image=base.image + 20)
        reader = Mock()
        reader.landmarks.side_effect = [np.zeros((478, 3)) for _ in range(8)]
        reader.feature.side_effect = [np.array([s]) for s in (.75, .748, .55)]
        good = dict(identity=None, yaw=-55., jaw=.01, eye=.01, expression=.01)
        with (patch("eval.weight_metrics.yaw", return_value=-55.),
              patch("eval.weight_metrics._geometry", side_effect=[
                  dict(good, expression=.02), dict(good, yaw=-52.),
                  dict(good, expression=.018), good]),
              patch("eval.wide_compare.improve", return_value=corrected),
              patch("eval.wide_compare.restore", return_value=strong),
              patch("eval.wide_compare.enhance", return_value=strong)):
            selected, fraction = refine_view(None, reader, np.ones(1), base, base, base)
        self.assertEqual(fraction, .35)
        self.assertEqual(selected.identity, .55)
        self.assertEqual(reader.feature.call_count, 3)
        self.assertIsNot(reader.feature.call_args_list[1].args[1], base.points)
        self.assertIs(reader.feature.call_args_list[2].args[1], base.points)
