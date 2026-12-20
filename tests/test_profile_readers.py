"""Per-direction isolation and exact input reuse without loading the models."""
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from tryon.deep import _supplied_sources
from tryon.face import Reject, Vision


class ProfileReaderTests(unittest.TestCase):
    def setUp(self):
        self.vision = v = Vision.__new__(Vision)
        v.mesh, v.segment, v.recognizer = Mock(), Mock(), Mock()
        v._side_mesh = v._side_segment = None
        v._new_mesh, v._new_segmenter = Mock(), Mock()
        v._readers = [Mock()]
        self.a, self.b = v.profile_readers()
        self.image = np.zeros((12, 16, 3), np.uint8)
        for i, reader in enumerate((self.a, self.b)):
            point = SimpleNamespace(x=.25, y=.5, z=.1*i)
            reader.mesh.process.return_value.multi_face_landmarks = [
                SimpleNamespace(landmark=[point]*478)]
            reader.recognizer.alignCrop.side_effect = lambda im, face: im + int(face[4])
            reader.recognizer.feature.return_value = np.array([3, 4], np.float32)

    def test_separate_models_with_stable_order_and_shared_front_masks(self):
        barrier = threading.Barrier(2, timeout=5)
        masks = object()

        def finish(im, *, front_masks, segmenter):
            self.assertIs(front_masks, masks)
            barrier.wait()
            return im, segmenter, None

        self.vision.finish = finish
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(r.portrait, self.image, np.ones(2), front_masks=masks)
                    for r in (self.a, self.b)]
            a, b = [job.result() for job in jobs]
        self.assertIs(a.hair, self.vision.segment)
        self.assertIs(b.hair, self.vision._side_segment)
        self.assertNotEqual(a.points[0, 2], b.points[0, 2])
        for reader in (self.a, self.b):
            reader.mesh.process.assert_called_once()
            reader.recognizer.feature.assert_called_once()

    @patch("tryon.face.mp.solutions.face_detection.FaceDetection")
    def test_upload_camera_has_independent_input_models_and_reuses_side_models(self, detector):
        v = self.vision
        v.detector, v._side_detector = Mock(), None
        camera = v.side_camera()
        for attr in ("detector", "mesh", "segment", "recognizer"):
            self.assertIsNot(getattr(camera, attr), getattr(v, attr))
        for attr in ("mesh", "segment", "recognizer"):
            self.assertIs(getattr(camera, attr), getattr(self.b, attr))
        self.assertIs(camera.detector, v.side_camera().detector)
        detector.assert_called_once()

    @patch("tryon.deep.read_photo", side_effect=lambda blob: blob)
    def test_uploaded_views_validated_concurrently_in_stable_order(self, read):
        primary, secondary = Mock(), Mock()
        primary.side_camera.return_value = secondary
        photos = dict(right=b"R", left=b"L")
        barrier = threading.Barrier(2, timeout=4)

        def prepare(blob, **options):
            barrier.wait()
            return blob, None, None, {}, blob + b"-mask"

        for camera, angle in ((primary, -21), (secondary, 25)):
            camera.prepare.side_effect = prepare
            camera.portrait.return_value = SimpleNamespace(angle=angle, identity=.8)
        with ThreadPoolExecutor(2) as pool:
            sources = _supplied_sources(primary, photos, "ref", pool)
        self.assertEqual([item[0] for item in sources], [b"R", b"L"])
        self.assertEqual([item[3] for item in sources], [b"R-mask", b"L-mask"])
        primary.portrait.assert_called_once_with(b"R", "ref", front_masks=b"R-mask")
        secondary.portrait.assert_called_once_with(b"L", "ref", front_masks=b"L-mask")

    @patch("tryon.deep.read_photo", side_effect=lambda blob: blob)
    def test_steep_uploads_are_verified_and_retake_uses_the_failing_slot(self, read):
        camera = Mock()
        camera.prepare.return_value = (self.image, None, None, {}, None)
        photos = dict(right=b"R", left=b"L")
        near = SimpleNamespace(angle=-58., identity=.78)
        other = SimpleNamespace(angle=62., identity=.74)
        camera.portrait.side_effect = [near, other, near, Reject("Out of focus.", "blur")]
        sources = _supplied_sources(camera, photos, "ref", None)
        self.assertEqual([source[2].angle for source in sources], [-58.,62.])
        self.assertTrue(camera.prepare.call_args.kwargs["profile_input"])
        with self.assertRaises(Reject) as error:
            _supplied_sources(camera, photos, "ref", None)
        self.assertEqual((error.exception.slot,error.exception.code),("left","blur"))

    @patch("tryon.deep.read_photo", side_effect=lambda blob: blob)
    def test_upload_failure_joins_peer_and_retains_direction_and_identity_checks(self, read):
        v = Mock()
        other = v.side_camera.return_value
        for camera in (v, other):
            camera.prepare.return_value = (self.image, None, None, {}, None)
        v.portrait.return_value = SimpleNamespace(angle=22, identity=.9)
        other.portrait.return_value = SimpleNamespace(angle=25, identity=.47)
        photos = dict(right=b"R", left=b"L")
        with ThreadPoolExecutor(2) as pool:
            with self.assertRaisesRegex(Reject, "right photo"):
                _supplied_sources(v, photos, "ref", pool)
            other.portrait.assert_called_once()
            v.portrait.return_value.angle = -22
            with self.assertRaisesRegex(Reject, "left photo"):
                _supplied_sources(v, photos, "ref", pool)

    def test_changed_pixels_or_alignment_are_rechecked_and_outputs_are_independent(self):
        r = self.a
        points = r.landmarks(self.image)
        points.fill(0)
        self.assertEqual(r.landmarks(self.image)[468, 0], 4)
        r.feature(self.image, points).fill(0)
        np.testing.assert_allclose(r.feature(self.image, points), [.6, .8])
        r.mesh.process.assert_called_once()
        r.recognizer.feature.assert_called_once()
        points[468, 0] += 1
        r.feature(self.image, points)
        self.image[0, 0, 2] = 1
        r.feature(self.image, points)
        r.landmarks(self.image)
        self.assertEqual(r.mesh.process.call_count, 2)
        self.assertEqual(r.recognizer.feature.call_count, 3)

    def test_only_models_survive_a_request_and_failures_are_not_cached(self):
        r = self.b
        r.mesh.process.side_effect = [SimpleNamespace(multi_face_landmarks=[]),
                                      r.mesh.process.return_value, r.mesh.process.return_value]
        with self.assertRaises(Reject):
            r.landmarks(self.image)
        r.feature(self.image, r.landmarks(self.image))
        _, again = self.vision.profile_readers()
        again.feature(self.image, again.landmarks(self.image))
        self.assertEqual(r.mesh.process.call_count, 3)
        self.assertEqual(r.recognizer.feature.call_count, 2)
        self.vision._new_mesh.assert_called_once()
        self.vision._new_segmenter.assert_called_once()

    @patch("tryon.face.FeatureReader")
    def test_side_recognizer_is_reused_by_the_standard_three_view_pool(self, reader):
        v = self.vision
        v._recognition_path = "test.onnx"
        v._readers = []
        _, side = v.profile_readers()
        reader.assert_called_once_with("test.onnx")
        main, first, _ = v.readers()
        self.assertIs(main, v)
        self.assertIs(first.recognizer, side.recognizer)
        self.assertIs(v.profile_readers()[1].recognizer, side.recognizer)
        self.assertEqual(reader.call_count, 2)
