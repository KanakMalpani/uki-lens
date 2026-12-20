"""Exercise the local deep-turn routes without models, networking or user photos."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2 as cv
from fastapi.testclient import TestClient

from tryon import api
from tryon.deep_api import mount_deep
from tryon.face import Reject


class DeepApiTests(unittest.TestCase):
    url = "/api/profile-turn?ids=1&target=60"

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = root
        self.photos = {"front": b"F", "right": b"R", "left": b"L"}
        self.render = Mock(return_value={"images": ["right", "left"]})
        engine = SimpleNamespace(root=root, frames={"1": None, "2": None}, deep_turn=self.render)
        app = api.create_app(engine)
        mount_deep(app, engine)
        self.client = self.enterContext(TestClient(app))

    def test_assets_and_preview_stay_local(self):
        root = self.root
        with patch.object(api, "WEB", root):
            for ext, mime in (("js", "text/javascript"), ("css", "text/css")):
                name = "deep-turns." + ext
                (root / name).write_bytes(b"asset")
                response = self.client.get("/" + name)
                self.assertEqual(response.content, b"asset")
                self.assertTrue(response.headers["content-type"].startswith(mime))
                self.assertEqual(response.headers["cache-control"], "no-store")
        response = self.client.post(self.url, content=b"x", headers={"Origin": "https://outside.example"})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.client.get(self.url).status_code, 405)
        self.render.assert_not_called()

    def test_profile_never_grants_an_action_session(self):
        self.render.return_value.update(session="inspection", actions=["cart"], eligible_actions=["size"])
        response = self.client.post(self.url, files=self.photos)
        self.render.assert_called_once_with(b"F", "1", 60, {"right": b"R", "left": b"L"})
        self.assertEqual(response.json(), {"images": ["right", "left"]})
        self.assertEqual(response.headers["cache-control"], "no-store")
        item = dict(session="inspection", pid="1", action="cart")
        self.assertEqual(self.client.post("/api/action", json=item).status_code, 403)

    def test_no_single_input_can_request_either_profile(self):
        for target in (60,65):
            url = f"/api/profile-turn?ids=1&target={target}"
            for suffix, kwargs in (("", {"content": b"selfie"}), ("&complete=1", {"content": b"x"}),
                                   ("&sample=0", {}), ("&sample=0", {"files": self.photos})):
                response = self.client.post(url + suffix, **kwargs)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["code"], "three_required")
            self.render.assert_not_called()
            response = self.client.post(url, files=self.photos)
            self.assertEqual(response.status_code, 200)
            self.render.assert_called_once_with(b"F", "1", target, {"left": b"L", "right": b"R"})
            self.render.reset_mock()

    def test_duplicates_are_rejected_before_model_admission(self):
        response = self.client.post(self.url, files=dict(self.photos,left=b"R"))
        self.assertEqual(response.json()["code"], "duplicate")
        self.render.assert_not_called()
        from tryon.engine import Engine
        for photos in (None, {}, {"right": b"right"}, {"right": b"right", "left": b"right"}):
            with self.assertRaises(Reject):
                Engine.deep_turn(None, b"front", "pid", 60, photos)

    def test_complete_profile_is_opt_in_and_not_actionable(self):
        self.render.return_value.update(session="private", complete=True, front={"image":"front"})
        result = self.client.post(self.url + "&complete=1", files=self.photos)
        self.render.assert_called_once_with(b"F","1",60,{"right":b"R","left":b"L"},complete=True)
        self.assertNotIn("session",result.json())
        self.assertTrue(result.json()["complete"])
        for query in ("&complete=yes","&complete=1&complete=0"):
            self.assertEqual(self.client.post(self.url+query,files=self.photos).status_code,400)

    def test_exactly_one_catalogue_frame_and_explicit_target(self):
        for query in ("ids=1", "target=60", "ids=1,2&target=60", "ids=3&target=60",
                      "ids=1&target=61", "ids=1&target=60.0", "ids=1&target=60&target=65",
                      "ids=1&ids=2&target=65", "ids=1&target=60&session=invalid"):
            with self.subTest(query=query):
                result = self.client.post("/api/profile-turn?" + query, content=b"front")
                self.assertEqual(result.status_code, 400)
        self.render.assert_not_called()

    def test_missing_duplicate_or_mixed_images(self):
        for suffix, kwargs in (("", {}), ("&sample=1", {}), ("&sample=0", {"content": b"x"}),
                               ("&sample=0", {"files": {"front": b"x"}}),
                               ("", {"files": {"front": b"x", "left": b"y"}}),
                               ("", {"files": [("front", b"x"), ("left", b"y"), ("left", b"z")]})):
            self.assertEqual(self.client.post(self.url + suffix, **kwargs).status_code, 400)
        self.render.assert_not_called()

    def test_upload_bounds_apply_to_each_input(self):
        with patch.object(api, "MAX_BYTES", 3):
            for slot in self.photos:
                response = self.client.post(self.url, files={**self.photos, slot: b"1234"})
                self.assertEqual(response.status_code, 413)
        self.render.assert_not_called()

    def test_retake_busy_and_private_opencv_failure(self):
        self.render.side_effect = Reject("Turn left.", "wrong_side", "left")
        response = self.client.post(self.url, files=self.photos)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"detail": "Turn left.", "code": "wrong_side", "slot": "left"})
        self.render.side_effect = Reject("Retry later.", "busy")
        response = self.client.post(self.url, files=self.photos)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["retry-after"], "2")
        self.render.side_effect = cv.error("private diagnostic")
        response = self.client.post(self.url, files=self.photos)
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("private", response.text)
