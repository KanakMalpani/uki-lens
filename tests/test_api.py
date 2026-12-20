import gc
import json
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np
from fastapi.testclient import TestClient

from tryon import api
from tryon.catalog import Frame


class FakeEngine:
    def __init__(self, root):
        self.root = root
        self.vision = SimpleNamespace(studio=SimpleNamespace(hardware="mock"))
        self.frames = {pid: Frame(pid, root/"frame.png", None, 134, "Medium")
                       for pid in ["1", "2", "4"]}
        self.calls = []

    def run(self, blob, ids, images=False):
        self.calls.append((blob, ids, images))
        rows = [dict(pid=pid, passed=pid != "2", images=["test"],
                     fit=dict(source="catalog" if pid == "1" else "assumed", band="Medium"))
                for pid in ids]
        return dict(session=str(len(self.calls)), results=rows)


class ApiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        samples = root / "AI Characters" / "Gallery"
        samples.mkdir(parents=True)
        (samples / "A.jpg").write_bytes(b"other")
        (samples / "Zed.png").write_bytes(b"preferred")
        self.engine = FakeEngine(root)
        self.client = TestClient(api.create_app(self.engine), client=("127.0.0.1", 50000))
        self.addCleanup(self.client.close)

    def test_profile_is_explicit_and_validated_before_inference(self):
        with patch.object(self.engine,"run",return_value=dict(session="test",results=[])) as run:
            for profile, economy in [("economy",True), ("standard",False)]:
                response = self.client.post("/api/try?ids=1&profile="+profile, content=b"front")
                self.assertEqual(response.status_code,200)
                run.assert_called_once_with(b"front",["1"],images=True,economy=economy)
                run.reset_mock()
            self.assertEqual(self.client.post("/api/try?ids=1&profile=invalid",content=b"front").status_code,400)
            run.assert_not_called()

    def test_temple_inspection_is_opt_in_and_cannot_create_action_session(self):
        url = "/api/try?ids=1&wide=true&sample=0"
        self.assertNotIn("/temples.js",self.client.get("/").text)
        self.assertEqual(self.client.get("/temples.js").status_code,404)
        self.assertEqual(self.client.post(url).status_code,400)
        self.assertEqual(self.engine.calls,[])
        self.engine.temple_preview = True
        with TestClient(api.create_app(self.engine)) as client:
            self.assertIn("/temples.js",client.get("/").text)
            self.assertEqual(client.get("/api/temple/1").status_code,404)
            self.assertEqual(client.post(url.replace("ids=1","ids=1,2")).status_code,400)
            self.assertEqual(client.post("/api/try?ids=1&wide=true",files={"front":b"jpeg"}).status_code,400)
            self.assertEqual(self.engine.calls,[])
            base = client.post("/api/try?ids=1&sample=0").json()
            payload = dict(session="inspection", results=[dict(pid="1",passed=True,views=[])])
            with patch.object(self.engine,"run",return_value=payload) as run:
                view = client.post(url).json()
                run.assert_called_once_with(b"other",["1"],images=True,wide=True)
                self.assertTrue(view["wide"])
                self.assertNotIn("session",view)
            action = dict(session="inspection",pid="1",action="cart")
            self.assertEqual(client.post("/api/action",json=action).status_code,403)
            action["session"] = base["session"]
            self.assertEqual(client.post("/api/action",json=action).status_code,200)

    def test_catalog_and_samples(self):
        response = self.client.get("/api/catalog")
        self.assertEqual(response.headers["cache-control"], "no-store")
        data = response.json()
        self.assertEqual(data["picks"], ["1","2","4"])
        self.assertEqual(data["hardware"], "mock")
        self.assertNotIn("Zed", response.text)
        sample = data["samples"][0]["id"]
        response = self.client.post(f"/api/try?ids=2,1&sample={sample}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.engine.calls, [(b"other", ["2", "1"], True)])
        self.assertEqual(self.client.get("/AI%20Characters/Gallery/A.jpg").status_code, 404)

    def test_demo_settings_only_reorder_known_samples_and_products(self):
        path = self.engine.root / "demo-picks.json"
        path.write_text(json.dumps(dict(picks=["4","1"], preferred=["../outside","Zed"])))
        with TestClient(api.create_app(self.engine, settings=path)) as client:
            response = client.get("/api/catalog")
            data = response.json()
            self.assertEqual(data["picks"], ["4","1"])
            self.assertEqual(len(data["frames"]), 3)
            self.assertEqual(len(data["samples"]), 2)
            self.assertNotIn("Zed", response.text)
            self.assertEqual(client.post("/api/try?ids=1&sample=0").status_code, 200)
            self.assertEqual(self.engine.calls, [(b"preferred", ["1"], True)])
        self.assertEqual(self.client.get("/api/catalog").json()["picks"], ["1","2","4"])

    def test_missing_or_bad_demo_preferences_use_catalogue_order(self):
        path = self.engine.root / "demo-picks.json"
        frames = {str(i): None for i in range(12,0,-1)}
        defaults = list(frames)[:10]
        self.assertEqual(api._demo_settings(path,frames), (defaults,[]))
        for text in ["{", "null", "[]", "{}", '{"picks":[1],"preferred":[42]}',
                     '{"picks":[["1"]]}', '{"picks":"1"}', '{"picks":["1","1"]}',
                     '{"picks":["1","99"]}', json.dumps(dict(picks=list(frames)))]:
            with self.subTest(text=text):
                path.write_text(text)
                self.assertEqual(api._demo_settings(path,frames), (defaults,[]))
        path.write_text('{"preferred":["Zed"]}')
        self.assertEqual(api._demo_settings(path,frames), (defaults,["Zed"]))

    def test_three_views(self):
        files = {"right": ("r.jpg", b"\xff\r\n"), "front": ("f.jpg", b"front"),
                 "left": ("l.jpg", b"\x00left")}
        report = dict(session="1", results=[], retake=dict(slot="left"))
        with patch.object(self.engine, "run", return_value=report) as run:
            response = self.client.post("/api/try?ids=1", files=files)
            self.assertEqual(response.json(), report)
            run.assert_called_once_with(b"front", ["1"], images=True,
                                        sides={"left": b"\x00left", "right": b"\xff\r\n"})
            error = api.Reject("Try again.")
            error.slot, error.code = "right", "bad_pose"
            run.side_effect = error
            response = self.client.post("/api/try?ids=1", files=files)
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json(), dict(detail="Try again.", slot="right", code="bad_pose"))

    def test_invalid_views(self):
        url = "/api/try?ids=1"
        files = [(slot, ("photo.jpg", b"abc")) for slot in ("front", "left", "right")]
        for bad in [files[:2], files[:2]+files[:1], files+files[:1],
                    files[:2]+[("other", ("x", b"a"))], files[:2]+[("right", ("x", b""))],
                    files[:2]+[("right", (None, "text"))]]:
            response = self.client.post(url, files=bad)
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["code"], "invalid_photo")
        self.assertEqual(self.client.post(url+"&sample=0", files=files).status_code, 400)
        headers = {"content-type": "multipart/form-data"}
        self.assertEqual(self.client.post(url, headers=headers, content=b"x").status_code, 400)
        with patch.object(api, "MAX_BYTES", 2):
            self.assertEqual(self.client.post(url, files=files).status_code, 413)
            self.assertEqual(self.client.post(url, headers=headers,
                                              content=b"x"*(api.MAX_METADATA+7)).status_code, 413)
        self.assertFalse(self.engine.calls)

    def test_thumbnail(self):
        pixels = np.full((300, 600, 3), 255, np.uint8)
        pixels[100:200, 50:550] = 0
        self.engine.frames["1"].front.write_bytes(cv.imencode(".png", pixels)[1].tobytes())
        response = self.client.get("/api/frame/1")
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        image = cv.imdecode(np.frombuffer(response.content, np.uint8), cv.IMREAD_COLOR)
        self.assertEqual(image.shape[:2], (64, 320))
        self.assertEqual(self.client.get("/api/frame/unknown").status_code, 404)

    def test_rejected_inputs(self):
        for query, blob in [("ids=1", b""), ("ids=3", b"x"), ("ids=1,1", b"x"),
                            ("ids=1&sample=0", b"x"), ("ids=1&sample=../A.jpg", b"")]:
            response = self.client.post("/api/try?" + query, content=blob)
            self.assertEqual(response.status_code, 400)
            self.assertIsInstance(response.json()["detail"], str)
        with patch.object(api, "MAX_BYTES", 3):
            response = self.client.post("/api/try?ids=1", content=iter([b"ab", b"cd"]))
            self.assertEqual(response.status_code, 413)
        for headers in [{"Origin": "https://other.example"}, {"Host": "other.example"},
                        {"Sec-Fetch-Site": "cross-site"}]:
            response = self.client.post("/api/try?ids=1", headers=headers, content=b"x")
            self.assertEqual(response.status_code, 403)
        self.assertFalse(self.engine.calls)

    def action(self, session="1", pid="1", action="cart", consent=False):
        return self.client.post("/api/action", json=dict(session=session, pid=pid,
                                                         action=action, consent=consent))

    def test_health_is_local_and_bounded(self):
        for headers in [{"Origin": "https://other.example"}, {"Host": "other.example"},
                        {"Sec-Fetch-Site": "cross-site"}]:
            self.assertEqual(self.client.get("/api/health", headers=headers).status_code, 403)
        with TestClient(self.client.app, client=("192.0.2.1", 50000)) as remote:
            self.assertEqual(remote.get("/api/health", headers={"Host": "localhost"}).status_code, 403)
        for _ in range(api.MAX_RECENT):
            self.client.post("/api/try?ids=1", content=b"photo")
        self.client.post("/api/try?ids=1,2", content=b"photo")
        response = self.client.get("/api/health")
        self.assertEqual(response.headers["cache-control"], "no-store")
        data = response.json()
        self.assertEqual(len(data["recent"]), api.MAX_RECENT)
        self.assertEqual(data["requests"], api.MAX_RECENT+1)
        self.assertEqual(data["completed_sets"], api.MAX_RECENT+1)
        self.assertEqual(data["rejected_sets"], 1)
        summary = data["summary"]
        self.assertEqual(summary["requests"], api.MAX_RECENT)
        self.assertEqual(summary["requested_sets"], api.MAX_RECENT+1)
        self.assertEqual(summary["completed_sets"], api.MAX_RECENT)
        self.assertEqual(summary["rejected_sets"], 1)
        self.assertIsNone(summary["paise_per_completed_set"])
        self.assertEqual(data["recent"][0]["reason"], "product_check")
        self.assertEqual(data["recent"][1]["reason"], "")
        self.assertFalse(data["retakes"])

    def test_health_empty_and_rejected(self):
        summary = self.client.get("/api/health").json()["summary"]
        self.assertEqual(summary, dict(limit=32, requests=0, requested_sets=0, completed_sets=0,
                                       rejected_sets=0, accepted_rate=None, engine_requests=0,
                                       p50_seconds=None, p95_seconds=None, paise_per_completed_set=None,
                                       budget_checked_sets=0, budget_violations=0))
        self.client.post("/api/try?ids=1", content=b"")
        summary = self.client.get("/api/health").json()["summary"]
        self.assertEqual(summary["accepted_rate"], 0)
        self.assertIsNone(summary["paise_per_completed_set"])
        self.assertIsNone(summary["p50_seconds"])

    def test_health_counts_batch_wait_and_individual_frame_costs(self):
        reports = [
            dict(session="a", total_seconds=19, queue_seconds=1, total_paise=48,
                 results=[dict(pid="1", passed=True, paise=20),
                          dict(pid="2", passed=False, paise=21),
                          dict(pid="4", passed=True, paise=7)]),
            dict(session="b", total_seconds=19, queue_seconds=3, total_paise=26,
                 results=[dict(pid="1", passed=False, paise=5),
                          dict(pid="2", passed=False, paise=21)]),
            dict(session="c", total_seconds=1, queue_seconds=0, total_paise=2,
                 retake=dict(code="blur"), results=[dict(pid="1", passed=False, paise=2)]),
            api.Reject("Busy", "busy"),
        ]
        with patch.object(self.engine, "run", side_effect=reports):
            for ids in ("1,2,4", "1,2", "1", "1,2"):
                self.client.post("/api/try?ids=" + ids, content=b"photo")
        data = self.client.get("/api/health").json()
        self.assertEqual(data["summary"], dict(
            limit=32, requests=4, requested_sets=8, completed_sets=2, rejected_sets=6,
            accepted_rate=.25, engine_requests=3, p50_seconds=20, p95_seconds=21.8,
            paise_per_completed_set=38, budget_checked_sets=6, budget_violations=3))
        self.assertEqual([r["budget_violations"] for r in data["recent"]], [0, 0, 2, 1])
        self.assertEqual(data["recent"][2]["seconds"], 19)
        self.assertEqual(data["recent"][2]["wall_seconds"], 22)

    def test_health_drops_private_data_and_releases_images(self):
        class PrivateData(dict):
            pass

        class EncodedPhoto(str):
            pass

        refs = []

        def render(blob, ids, images):
            face = PrivateData(similarity=[.985], points=[7, 8])
            photo = EncodedPhoto("private-portrait")
            refs.extend([weakref.ref(face), weakref.ref(photo)])
            return dict(session="secret-session", face=face, total_seconds=.81, total_paise=4.1,
                        results=[dict(pid=ids[0], passed=True, images=[photo])])

        with patch.object(self.engine, "run", render):
            self.assertEqual(self.client.post("/api/try?ids=4&sample=0").status_code, 200)
        gc.collect()
        self.assertTrue(refs and all(ref() is None for ref in refs))
        self.assertEqual(self.action("secret-session", "4").status_code, 200)
        data = self.client.get("/api/health").json()
        self.assertEqual(data.pop("summary"), dict(
            limit=32, requests=1, requested_sets=1, completed_sets=1, rejected_sets=0,
            accepted_rate=1, engine_requests=1, p50_seconds=.81, p95_seconds=.81,
            paise_per_completed_set=4.1, budget_checked_sets=0, budget_violations=0))
        self.assertEqual(data, dict(requests=1, completed_sets=1, rejected_sets=0,
                                    allowed_actions=1, denied_actions=0, retakes={},
                                    recent=[dict(mode="single", seconds=.81, paise=4.1,
                                                 wall_seconds=.81, budget_checked_sets=0,
                                                 budget_violations=0,
                                                 passed=1, requested=1, reason="")]))

    def test_health_retakes_use_only_known_codes(self):
        files = {slot: ("private.jpg", b"selfie") for slot in ("front", "left", "right")}
        report = dict(session="secret", results=[], retake=dict(code="wrong_side", message="private"))
        with patch.object(self.engine, "run", return_value=report) as run:
            self.client.post("/api/try?ids=1,2", files=files)
            run.side_effect = api.Reject("private message", "private.jpg")
            self.client.post("/api/try?ids=1", content=b"selfie")
        response = self.client.get("/api/health")
        self.assertNotIn("private", response.text)
        data = response.json()
        self.assertEqual(data["retakes"], dict(invalid_photo=1, wrong_side=1))
        self.assertEqual(data["rejected_sets"], 3)
        self.assertEqual([(r["mode"], r["reason"]) for r in data["recent"]],
                         [("single", "invalid_photo"), ("three", "wrong_side")])

    def test_busy_does_not_request_a_new_photo(self):
        with patch.object(self.engine, "run", side_effect=api.Reject("Busy", "busy")):
            response = self.client.post("/api/try?ids=1", content=b"photo")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("slot", response.json())
        health = self.client.get("/api/health").json()
        self.assertEqual(health["retakes"], {})
        self.assertEqual(health["recent"][0]["reason"], "busy")

    def test_injected_actions_do_not_mutate_cart(self):
        self.client.post("/api/try?ids=1", content=b"photo")
        injected = dict(session="1", pid="1", action="cart", passed=True, cart=["2"])
        self.assertEqual(self.client.post("/api/action", json=injected).status_code, 400)
        self.assertEqual(self.client.post("/api/action", content=b"x"*4097).status_code, 413)
        self.assertEqual(self.action(action="cart;purchase").status_code, 403)
        self.assertEqual(self.action(pid="1,2").status_code, 403)
        self.assertEqual(self.action(action="size").json()["cart"], [])
        data = self.client.get("/api/health").json()
        self.assertEqual((data["allowed_actions"], data["denied_actions"]), (1, 4))

    def test_cart_exception_requires_explicit_review_per_product_and_session(self):
        for code in ("isolated_foreground","frame_recovery","intermediate_pose"):
            with self.subTest(code=code):
                report = self.engine.run(b"demo", ["1","2","4"])
                report["face"] = {code:True}
                sid = report["session"]
                with patch.object(self.engine,"run",return_value=report):
                    data = self.client.post("/api/try?ids=1,2,4",content=b"demo").json()
                evidence = data["results"][0]["evidence"]
                self.assertTrue(evidence["cart_review"])
                self.assertIn("review", evidence["eligible_actions"])
                self.assertNotIn("cart", evidence["eligible_actions"])
                self.assertEqual(self.action(sid,consent=True).status_code,403)
                self.assertEqual(self.action(sid,action="review").status_code,403)
                self.assertEqual(self.action(sid,"2","review",True).status_code,403)
                self.assertEqual(self.action(sid,"1","review",True).json()["cart"],[])
                self.assertEqual(self.action(sid,"1","review",True).status_code,403)
                self.assertEqual(self.action(sid,"4").status_code,403)
                self.assertEqual(self.action(sid).json()["cart"],["1"])
                self.assertEqual(self.action(sid,action="download").status_code,403)

    def test_all_review_reasons_survive_and_approval_expires_with_session(self):
        with patch.object(api, "monotonic", return_value=0):
            for _ in range(2):
                report = self.engine.run(b"demo", ["1"])
                report["face"] = dict(isolated_foreground=True,frame_recovery={"pixels":500})
                with patch.object(self.engine,"run",return_value=report):
                    row = self.client.post("/api/try?ids=1", content=b"demo").json()["results"][0]
                self.assertIn("Other faces",row["evidence"]["cart_review"])
                self.assertIn("original glasses",row["evidence"]["cart_review"])
            self.assertEqual(self.action("1","1","review",True).status_code,200)
            self.assertEqual(self.action("2").status_code,403)
        with patch.object(api, "monotonic", return_value=api.TTL):
            self.assertEqual(self.action("1").status_code,403)

    def test_side_only_foreground_isolation_cannot_bypass_review(self):
        for name in ("left","right"):
            report = self.engine.run(b"demo",["1"])
            report["face"] = dict(front_source="aligned",angles=[0,-24,24],
                                  sides={name:dict(isolated_foreground=True)})
            files = {s:("photo.jpg",s.encode()) for s in ("front","right","left")}
            with patch.object(self.engine,"run",return_value=report):
                row = self.client.post("/api/try?ids=1",files=files).json()["results"][0]
            self.assertIn("isolated_foreground",row["evidence"]["recovery"]["routes"])
            self.assertIn("Other faces",row["evidence"]["cart_review"])
            sid = report["session"]
            self.assertEqual(self.action(sid).status_code,403)
            self.assertEqual(self.action(sid,"1","review","true").status_code,400)
            self.assertEqual(self.action(sid).status_code,403)
            self.assertEqual(self.action(sid,"1","review",True).status_code,200)
            self.assertEqual(self.action(sid).json()["cart"],["1"])

    def test_actions(self):
        self.client.post("/api/try?ids=1,2", content=b"photo")
        self.client.post("/api/try?ids=4", content=b"other")
        self.assertEqual(self.engine.calls[0], (b"photo", ["1", "2"], True))
        for _ in range(2):
            self.assertEqual(self.action().json(), dict(ok=True, cart=["1"]))
        for request in [self.action(pid="2"), self.action(session="2"),
                        self.action(action="download"), self.action(action="purchase"),
                        self.action("2", "4", "size")]:
            self.assertEqual(request.status_code, 403)
        self.assertEqual(self.action(action="download", consent="true").status_code, 400)
        self.assertTrue(self.action(action="download", consent=True).json()["ok"])
        self.assertTrue(self.action(action="size").json()["ok"])
        self.assertEqual(self.action("2", "4").json()["cart"], ["4"])
        data = self.client.get("/api/health").json()
        self.assertEqual((data["allowed_actions"], data["denied_actions"]), (5, 6))

    @patch.object(api, "MAX_SESSIONS", 1)
    def test_session_capacity_and_expiry(self):
        with patch.object(api, "monotonic", return_value=0):
            for _ in range(2):
                self.client.post("/api/try?ids=1", content=b"photo")
            self.assertEqual(self.action().status_code, 403)
            self.assertEqual(self.action(session="2").status_code, 200)
        with patch.object(api, "monotonic", return_value=api.TTL):
            self.assertEqual(self.action(session="2").status_code, 403)
        data = self.client.get("/api/health").json()
        self.assertEqual((data["allowed_actions"], data["denied_actions"]), (1, 2))
