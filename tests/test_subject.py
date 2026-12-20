"""Fail closed unless a single separated foreground subject can be verified."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from tryon.subject import isolate_foreground


def detection(left, top, side, confidence=.9):
    box = SimpleNamespace(xmin=left, ymin=top, width=side, height=side)
    return SimpleNamespace(location_data=SimpleNamespace(relative_bounding_box=box),
                           score=[confidence])


def face(left, top, width, height):
    center = SimpleNamespace(x=left+width/2, y=top+height/2, z=0.)
    points = [center] * 478
    points[10] = SimpleNamespace(x=left, y=top, z=0.)
    points[152] = SimpleNamespace(x=left+width, y=top+height, z=0.)
    return SimpleNamespace(landmark=points)


class SubjectTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((640, 640, 3), 80, np.uint8)
        self.primary = detection(.25, .25, .5, .8)
        self.secondary = detection(.06, .27, .12, .95)
        self.main = face(.30, .25, .40, .50)
        self.other = face(.06, .27, .12, .12)
        self.bg = np.ones((640, 640), np.float32)
        self.bg[90:560, 160:480] = 0
        self.bg[160:300, 20:120] = 0  # a separate connected component
        self.segment = Mock()
        self.segment.segment.return_value.confidence_masks = [Mock(numpy_view=lambda: self.bg)]
        self.detector = Mock()
        self.detector.process.return_value.detections = [self.primary]

    def recover(self, *, detections=None, initial=None, after=None):
        mesh = Mock()
        mesh.process.side_effect = [
            SimpleNamespace(multi_face_landmarks=faces) for faces in
            (initial if initial is not None else [self.other, self.main],
             after if after is not None else [self.main])]
        if detections is None:
            detections = [self.secondary, self.primary]
        return isolate_foreground(self.image, detections, self.detector, mesh, self.segment)

    def test_two_meshes_or_two_detections_keep_only_verified_subject(self):
        for detections in ([self.primary], [self.secondary, self.primary]):
            clean, points, side = self.recover(detections=detections)
            self.assertEqual(side, 320)
            np.testing.assert_array_equal(points[1], [320, 320, 0])
            np.testing.assert_array_equal(clean[200:420, 200:420], self.image[200:420, 200:420])
            self.assertTrue((clean[:, :140] == 255).all())
            self.assertTrue((self.image == 80).all())
            self.assertTrue((self.detector.process.call_args.args[0][:, :140] == 255).all())

    def test_reject_unclear_detector_or_mesh_evidence_before_segmentation(self):
        for candidates in ([], [self.primary, self.secondary, self.secondary],
                           [self.primary, detection(.05, .25, .48)],
                           [self.primary, detection(.20, .30, .12)],
                           [self.primary, detection(.80, .30, .12)],
                           [detection(.25, .25, .5, .50)], [detection(.01, .25, .50)]):
            self.assertIsNone(self.recover(detections=candidates))
        for initial in ([], [self.main], [self.main, face(.01, .25, .24, .24)],
                        [self.main, face(.25, .25, .12, .12)],
                        [self.main, face(.06, .25, .12, .45)],
                        [self.main, face(-.01, .25, .12, .12)]):
            self.assertIsNone(self.recover(detections=[self.primary], initial=initial))
        self.segment.segment.assert_not_called()

    def test_reject_merged_or_missing_subject_mask(self):
        self.bg[190:210, 110:185] = 0
        self.assertIsNone(self.recover())
        self.bg[:] = 1
        self.assertIsNone(self.recover())
        self.detector.process.assert_not_called()

    def test_off_crop_detection_excludes_entire_strip_on_either_side(self):
        dominant = detection(.325, .325, .35)
        self.detector.process.return_value.detections = [dominant]
        self.bg[:] = 1
        self.bg[90:560, 200:440] = 0
        # A second person can touch the first at the shoulders.
        self.bg[470:540, :] = 0
        self.bg[160:520, 10:70] = 0
        self.bg[160:520, 570:630] = 0
        for other, excluded in [(detection(.02, .32, .08), slice(None, 159)),
                                (detection(.90, .32, .08), slice(481, None))]:
            clean, _, _ = self.recover(detections=[other, dominant], initial=[self.main])
            self.assertTrue((clean[:, excluded] == 255).all())
            self.assertTrue((clean[260:360, 260:360] == 80).all())
            self.assertTrue((self.image == 80).all())

    def test_cropped_shoulder_uses_only_visible_fabric_below_the_face(self):
        dominant = detection(.325, .325, .35)
        self.detector.process.return_value.detections = [dominant]
        self.bg[:] = 1
        self.bg[90:400, 200:440] = 0
        self.bg[400:] = 0
        cloth = np.zeros_like(self.bg)
        masks = self.segment.segment.return_value.confidence_masks
        masks.extend([None, None, None, Mock(numpy_view=lambda: cloth)])
        for other, excluded, outer in [(detection(.02, .32, .08), slice(None, 159), 118),
                                       (detection(.90, .32, .08), slice(481, None), 521)]:
            self.image[:] = 80
            self.image[:, excluded] = [0, 255, 0]
            cloth[400:] = 1
            cloth[-3:] = 0
            clean, _, _ = self.recover(detections=[other, dominant], initial=[self.main])
            self.assertTrue((clean[:395, excluded] == 255).all())
            self.assertTrue((clean[:410, outer] == 255).all())
            self.assertTrue((clean[490, outer] == 80).all())
            np.testing.assert_array_equal(clean[:, :, 0], clean[:, :, 1])
            # A hand or hair across the source strip disables continuation.
            cloth[490:510] = 0
            clean, _, _ = self.recover(detections=[other, dominant], initial=[self.main])
            self.assertTrue((clean[:, excluded] == 255).all())

    def test_missing_mesh_needs_strong_primary_and_clear_crop_boundary(self):
        dominant = detection(.325, .325, .35)
        distant = detection(.90, .32, .08)
        self.detector.process.return_value.detections = [dominant]
        for pair in ([detection(.325, .325, .35, .74), distant],
                     [dominant, detection(.87, .32, .08)],
                     [dominant, detection(.90, .32, .17)]):
            self.assertIsNone(self.recover(detections=pair, initial=[self.main]))
        self.segment.segment.assert_not_called()
        # A face-level connection is ambiguous even with a dominant detection.
        self.bg[200:260, 440:] = 0
        self.assertIsNone(self.recover(detections=[dominant, distant], initial=[self.main]))
        self.detector.process.assert_not_called()

    def test_reject_ambiguous_redetection_or_anchor_drift(self):
        for after in ([], [self.main, self.other], [face(.34, .25, .40, .50)]):
            self.assertIsNone(self.recover(after=after))
        for found in ([], [self.secondary], [self.primary, self.secondary]):
            self.detector.process.return_value.detections = found
            self.assertIsNone(self.recover())
