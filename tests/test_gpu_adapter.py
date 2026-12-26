"""Exercise the temporary storefront in memory, with no listener or real photos."""
import json
import unittest
from unittest.mock import patch

import httpx

from hosted import gpu_adapter as adapter


SITE = "https://store.example"
PREFIX = "/test-route/api/"
JPEG = {"Origin": SITE, "Content-Type": "image/jpeg"}


def triplet(front=b"F"):
    return dict(headers={"Origin": SITE}, files=dict(front=front, left=b"L", right=b"R"))


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.now = 10
        self.enterContext(patch.object(adapter, "monotonic", lambda: self.now))
        self.calls = []
        self.deadline = self.now + 2 * adapter.BROWSER_TTL
        upstream = await self.enterAsyncContext(httpx.AsyncClient(
            base_url="http://127.0.0.1", transport=httpx.MockTransport(self.upstream)))
        self.app = await adapter.make_adapter(upstream, "test-route", SITE, self.deadline)
        self.assertEqual([r.url.path for r in self.calls], ["/api/catalog"])
        self.calls.clear()
        self.a = await self.browser()
        self.b = await self.browser()

    async def browser(self):
        return await self.enterAsyncContext(httpx.AsyncClient(
            base_url=SITE, transport=httpx.ASGITransport(app=self.app)))

    def upstream(self, request):
        self.calls.append(request)
        path = request.url.path
        if path == "/api/catalog":
            return httpx.Response(200, json=dict(
                frames=[dict(pid=str(i)) for i in range(1, 13)], picks=["11", "1"],
                samples=[dict(id="private-sample")], hardware="private-host",
                default_profile="economy"))
        if path == "/api/frame/1":
            return httpx.Response(200, content=b"thumbnail", headers={"content-type": "image/jpeg"})
        if path == "/api/temple/1":
            return httpx.Response(200, content=b"catalogue", headers={"content-type": "image/jpeg"})
        if path == "/api/frame/2":
            return httpx.Response(200, text="private diagnostic")
        if path == "/api/profile-turn":
            multi = request.headers["content-type"].startswith("multipart/form-data")
            data = dict(pid=request.url.params["ids"], target=60, seconds=2.3,
                        mode="three" if multi else "single",
                        views=[dict(yaw=yaw, image="portrait", detail="ear-detail",
                                    source="generated", warning="") for yaw in (-57, 59)])
            if b"unexpected" in request.content:
                data.update(session="profile-session", actions=["download"])
            if request.url.params.get("complete") and b"missing" not in request.content:
                data.update(front=dict(image="straight",debug="private"), complete=True, review_required=False)
                if b"partial" in request.content:
                    data["views"][1]["image"] = None
                    data["complete"] = False
            return httpx.Response(200, json=data)
        if path == "/api/try":
            if request.content == b"ten":
                return httpx.Response(200, content=self.batch, headers={"content-type":"application/json"})
            if request.content == b"retake":
                return httpx.Response(400, json=dict(code="bad_pose", detail="Try again."))
            if request.content == b"offline":
                raise httpx.ConnectError("private-host unavailable")
            if request.url.params.get("wide") == "true":
                preview = dict(wide=True, total_paise=8, total_seconds=2,
                               results=[dict(pid="1", passed=True, images=["front", "right", "left"])],
                               temples={"1": dict(details=["close-up", "close-up"])})
                if request.content == b"unexpected":
                    preview["session"] = "preview-session"
                return httpx.Response(200, json=preview)
            return httpx.Response(200, json=dict(
                session="first-session", total_paise=5, total_seconds=1,
                results=[dict(pid="1", passed=True, images=["front", "right", "left"])]))
        if path == "/api/action":
            if json.loads(request.content).get("consent") is True:
                return httpx.Response(200, json=dict(ok=True, cart=[]))
            return httpx.Response(403, json=dict(detail="Consent required."))
        return httpx.Response(200, json=dict(private="unrestricted diagnostics"))

    async def test_shortlist_cookie_and_thumbnail_cache(self):
        response = await self.a.get(PREFIX + "catalog")
        self.assertEqual(response.status_code, 200)
        catalog = response.json()
        self.assertEqual(catalog["samples"], [])
        self.assertNotIn("private", response.text)
        self.assertEqual(catalog["default_profile"], "economy")
        self.assertEqual(catalog["picks"], ["11", *map(str, range(1, 10))])
        self.assertEqual([f["pid"] for f in catalog["frames"]], catalog["picks"])
        cookie = response.headers["set-cookie"].lower()
        for flag in ("__host-beyond-lens=", "httponly", "secure", "samesite=strict", "path=/"):
            self.assertIn(flag, cookie)
        self.assertNotIn("domain=", cookie)
        for _ in range(2):
            image = await self.a.get(PREFIX + "frame/1")
            self.assertEqual(image.headers["content-type"], "image/jpeg")
            self.assertEqual(image.content, b"thumbnail")
            self.assertIn("no-store", image.headers["cache-control"])
        self.assertEqual([r.url.path for r in self.calls], ["/api/frame/1"])
        wrong = await self.a.get(PREFIX + "frame/2")
        self.assertEqual(wrong.status_code, 404)
        self.assertNotIn("private", wrong.text)

    async def test_only_owner_can_download_and_consent_is_enforced_upstream(self):
        for browser in (self.a, self.b):
            await browser.get(PREFIX + "catalog")
        self.assertNotEqual(self.a.cookies[adapter.COOKIE], self.b.cookies[adapter.COOKIE])
        result = await self.a.post(PREFIX + "try?ids=1&profile=economy", content=b"portrait",
                                   headers={**JPEG, "X-Browser": "untrusted"})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["results"][0]["images"], ["front", "right", "left"])
        request, = self.calls
        self.assertEqual(request.content, b"portrait")
        self.assertEqual(dict(request.url.params), {"ids": "1", "profile": "economy"})
        for header in ("cookie", "origin", "x-browser"):
            self.assertNotIn(header, request.headers)
        item = dict(action="download", session=result.json()["session"], pid="1", consent=True)
        for visitor, payload, status in ((self.b, item, 403), (self.a, item | dict(pid="12"), 403),
                                         (self.a, item | dict(consent=False), 403), (self.a, item, 200)):
            response = await visitor.post(PREFIX + "action", headers={"Origin": SITE}, json=payload)
            self.assertEqual(response.status_code, status)
        self.assertTrue(response.json()["ok"])
        self.assertEqual([r.url.path for r in self.calls], ["/api/try", "/api/action", "/api/action"])
        self.assertEqual([json.loads(r.content)["consent"] for r in self.calls[1:]], [False, True])
        for visitor, counts in ((self.a, (1, 1, 1, 2)), (self.b, (0, 0, 0, 1))):
            response = await visitor.get(PREFIX + "health")
            stats = response.json()
            self.assertEqual((stats["requests"], stats["completed_sets"],
                              stats["allowed_actions"], stats["denied_actions"]), counts)
            for private in ("first-session", "private", "portrait", "images", "pid"):
                self.assertNotIn(private, response.text)
        self.assertNotIn("/api/health", [r.url.path for r in self.calls])

    async def test_temple_only_shortlisted_jpegs_and_separate_from_front(self):
        url = PREFIX + "temple/1"
        self.assertEqual((await self.a.get(url)).status_code, 403)
        await self.a.get(PREFIX + "catalog")
        for suffix, status in (("12",404),("1/extra",404),("1?sample=0",400),("",404)):
            self.assertEqual((await self.a.get(PREFIX + "temple/" + suffix)).status_code, status)
        self.assertEqual((await self.a.post(url, headers=JPEG)).status_code, 404)
        self.assertEqual((await self.a.get(url, headers={"Sec-Fetch-Site":"cross-site"})).status_code,403)
        self.assertFalse(self.calls)
        self.assertEqual((await self.a.get(PREFIX + "frame/1")).content, b"thumbnail")
        for _ in range(2):
            image = await self.a.get(url)
            self.assertEqual(image.content, b"catalogue")
            self.assertEqual(image.headers["content-type"], "image/jpeg")
            self.assertIn("no-store", image.headers["cache-control"])
        wrong = await self.a.get(PREFIX + "temple/2")
        self.assertEqual(wrong.status_code, 404)
        self.assertNotIn("private", wrong.text)
        self.assertEqual([r.url.path for r in self.calls], ["/api/frame/1","/api/temple/1","/api/temple/2"])
        self.assertEqual((await self.b.get(url)).status_code, 403)

    async def test_wider_preview_never_grants_session_or_displaces_normal_result(self):
        await self.a.get(PREFIX + "catalog")
        url = PREFIX + "try?ids=1&profile=economy&wide="
        normal = await self.a.post(url + "false", content=b"portrait", headers=JPEG)
        self.assertEqual(normal.json()["session"], "first-session")
        wide = await self.a.post(url + "true", content=b"portrait", headers=JPEG)
        self.assertTrue(wide.json()["wide"])
        self.assertNotIn("session", wide.json())
        self.assertNotIn("set-cookie", wide.headers)
        self.assertEqual(wide.json()["temples"]["1"]["details"], ["close-up", "close-up"])
        self.assertEqual(dict(self.calls[-1].url.params), {"ids":"1","wide":"true","profile":"economy"})
        self.assertEqual(self.calls[-1].content, b"portrait")
        self.assertNotIn("cookie", self.calls[-1].headers)
        health = await self.a.get(PREFIX + "health")
        self.assertEqual([row["mode"] for row in health.json()["recent"]], ["wide", "single"])
        self.assertNotIn("close-up", health.text)
        bad = await self.a.post(url + "true", content=b"unexpected", headers=JPEG)
        self.assertEqual(bad.status_code, 502)
        self.assertNotIn("preview-session", bad.text)
        for session, status in (("preview-session",403),("first-session",200)):
            result = await self.a.post(PREFIX + "action", headers={"Origin":SITE},
                json=dict(action="download", session=session, pid="1", consent=True))
            self.assertEqual(result.status_code, status)

    async def test_wide_validation_and_shared_rate_limit(self):
        await self.a.get(PREFIX + "catalog")
        url = PREFIX + "try?ids=1&wide=true"
        for query in ("ids=1,2&wide=true","ids=1&wide=true&wide=false","ids=1&wide=",
                      "ids=1&wide=yes","ids=1&wide=1","ids=12&wide=true","ids=1&wide=true&sample=0"):
            result = await self.a.post(PREFIX + "try?" + query, headers=JPEG, content=b"x")
            self.assertEqual(result.status_code, 400, query)
        response = await self.a.post(url, files={"front":("front.jpg",b"x")}, headers={"Origin":SITE})
        self.assertEqual(response.status_code, 400)
        self.assertFalse(self.calls)
        for _ in range(12):
            self.assertEqual((await self.a.post(url, content=b"x", headers=JPEG)).status_code, 200)
        for path in (url, PREFIX + "try?ids=1"):
            self.assertEqual((await self.a.post(path, content=b"x", headers=JPEG)).status_code, 429)
        self.assertEqual(len(self.calls), 12)

    async def test_ten_frame_payload_with_details_round_trips_intact(self):
        picks = (await self.a.get(PREFIX + "catalog")).json()["picks"]
        self.batch = json.dumps(dict(
            session="batch-session",
            results=[dict(pid=pid, passed=True, images=["x"*100_000]*3) for pid in picks],
            temples={pid: dict(details=["y"*120_000]*2) for pid in picks},
        )).encode()
        response = await self.a.post(PREFIX + "try?ids=" + ",".join(picks), headers=JPEG, content=b"ten")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, self.batch)
        self.assertEqual(int(response.headers["content-length"]), len(self.batch))
        self.assertIn("no-store", response.headers["cache-control"])
        health = await self.a.get(PREFIX + "health")
        self.assertEqual(health.json()["completed_sets"], 10)
        self.assertNotIn("details", health.text)

    async def test_profile_turn_requires_visitor_origin_and_one_pick_at_60(self):
        path = PREFIX + "profile-turn?"
        url = path + "ids=1&target=60"
        guest = await self.a.post(url, headers=JPEG, content=b"x")
        self.assertEqual(guest.status_code, 403)
        await self.a.get(PREFIX + "catalog")
        for headers in ({"Content-Type": "image/jpeg"}, {**JPEG, "Origin": "https://other.example"},
                        {**JPEG, "Sec-Fetch-Site": "cross-site"}):
            result = await self.a.post(url, headers=headers, content=b"x")
            self.assertEqual(result.status_code, 403)
        for query in ("", "ids=1", "target=60", "ids=1,2&target=60", "ids=12&target=60",
                      "ids=1&target=65", "ids=1&target=60.0", "ids=1&target=060",
                      "ids=1&target=60&sample=0", "ids=1&target=60&wide=true",
                      "ids=1&target=60&action=cart", "ids=1&target=60&session=first-session",
                      "ids=1&ids=1&target=60", "ids=1&target=60&target=60"):
            result = await self.a.post(path + query, headers=JPEG, content=b"x")
            self.assertEqual(result.status_code, 400, query)
        self.assertFalse(self.calls)

    async def test_profile_turn_requires_multipart_without_exposing_private_data(self):
        await self.a.get(PREFIX + "catalog")
        url = PREFIX + "profile-turn?ids=11&target=60"
        single = await self.a.post(url, headers=JPEG, content=b"photo")
        self.assertEqual(single.status_code, 400)
        self.assertFalse(self.calls)
        request = self.a.build_request("POST", url, **triplet())
        original = await request.aread()
        result = await self.a.send(request)
        self.assertEqual(result.status_code, 200)
        data = result.json()
        self.assertEqual((data["mode"], data["target"], data["pid"]), ("three", 60, "11"))
        self.assertEqual([v["yaw"] for v in data["views"]], [-57, 59])
        self.assertNotIn("session", data)
        self.assertNotIn("set-cookie", result.headers)
        self.assertIn("no-store", result.headers["cache-control"])
        sent = self.calls[-1]
        self.assertEqual(sent.url.path, "/api/profile-turn")
        self.assertEqual(dict(sent.url.params), {"ids": "11", "target": "60"})
        self.assertEqual(sent.content, original)
        self.assertEqual(sent.headers["content-type"], result.request.headers["content-type"])
        self.assertNotIn("cookie", sent.headers)
        self.assertNotIn("origin", sent.headers)
        health = await self.a.get(PREFIX + "health")
        for private in ("portrait", "ear-detail", "front.jpg", "pid", "views"):
            self.assertNotIn(private, health.text)

    async def test_direct_profile_returns_only_validated_triptych_fields(self):
        await self.a.get(PREFIX + "catalog")
        url = PREFIX + "profile-turn?ids=1&target=60&complete="
        for bad in ("", "0", "false", "1&complete=1"):
            response = await self.a.post(url+bad, headers=JPEG, content=b"photo")
            self.assertEqual(response.status_code, 400)
        self.assertFalse(self.calls)
        for payload in (b"photo", b"partial"):
            response = await self.a.post(url+"1", **triplet(payload))
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["front"], {"image":"straight"})
            self.assertEqual(response.json()["complete"], payload==b"photo")
            self.assertNotIn("session", response.json())
            self.assertEqual(self.calls[-1].url.params["complete"], "1")
        for payload in (b"missing", b"unexpected"):
            response = await self.a.post(url+"1", **triplet(payload))
            self.assertEqual(response.status_code, 502)

    async def test_profile_turn_never_authorizes_or_replaces_an_action_session(self):
        await self.a.get(PREFIX + "catalog")
        normal = await self.a.post(PREFIX + "try?ids=1", headers=JPEG, content=b"front")
        url = PREFIX + "profile-turn?ids=1&target=60"
        result = await self.a.post(url, **triplet(b"unexpected"))
        self.assertEqual(result.status_code, 502)
        self.assertNotIn("profile-session", result.text)
        self.assertNotIn("actions", result.json())
        for session, status in (("profile-session", 403), (normal.json()["session"], 200)):
            response = await self.a.post(PREFIX + "action", headers={"Origin": SITE},
                json=dict(session=session, pid="1", action="download", consent=True))
            self.assertEqual(response.status_code, status)
        self.assertEqual([r.url.path for r in self.calls], ["/api/try", "/api/profile-turn", "/api/action"])

    async def test_browser_expiry_and_adapter_deadline(self):
        await self.a.get(PREFIX + "catalog")
        old = self.a.cookies[adapter.COOKIE]
        await self.a.post(PREFIX + "try?ids=1", headers=JPEG, content=b"portrait")
        self.now += adapter.BROWSER_TTL
        self.assertEqual((await self.a.get(PREFIX + "health")).status_code, 403)
        await self.a.get(PREFIX + "catalog")
        self.assertNotEqual(old, self.a.cookies[adapter.COOKIE])
        self.assertEqual((await self.a.get(PREFIX + "health")).json()["requests"], 0)
        old_action = dict(action="download", session="first-session", pid="1", consent=True)
        response = await self.a.post(PREFIX + "action", json=old_action, headers={"Origin": SITE})
        self.assertEqual(response.status_code, 403)
        self.now = self.deadline
        for path in ("catalog", "health", "frame/1"):
            self.assertEqual((await self.a.get(PREFIX + path)).status_code, 410)
        self.assertEqual((await self.a.post(PREFIX + "try?ids=1", headers=JPEG,
                                           content=b"portrait")).status_code, 410)
        self.assertEqual([r.url.path for r in self.calls], ["/api/try"])

    async def test_origin_shortlist_and_routes_blocked_before_forwarding(self):
        for path in ("health", "frame/1"):
            self.assertEqual((await self.a.get(PREFIX + path)).status_code, 403)
        await self.a.get(PREFIX + "catalog")
        for path in ("/api/health", "/wrong/api/health", "/docs", "/openapi.json",
                     PREFIX + "sample/0", PREFIX + "frame/12", PREFIX + "try", PREFIX + "action"):
            self.assertEqual((await self.a.get(path)).status_code, 404, path)
        for headers in ({}, {"Origin": "https://other.example"},
                        {"Origin": SITE, "Sec-Fetch-Site": "cross-site"}):
            result = await self.a.post(PREFIX + "try?ids=1", content=b"photo", headers=headers)
            self.assertEqual(result.status_code, 403)
            self.assertEqual(result.headers["cdn-cache-control"], "no-store")
        self.assertEqual((await self.a.post(PREFIX + "health", headers=JPEG)).status_code, 404)
        self.assertEqual((await self.a.get(PREFIX + "catalog?sample=0")).status_code, 400)
        for query in ("", "ids=1&sample=0", "ids=12", "ids=1,1", "ids=1&ids=2", "ids=1&profile=x"):
            result = await self.a.post(PREFIX + "try?" + query, headers=JPEG, content=b"photo")
            self.assertEqual(result.status_code, 400, query)
        self.assertFalse(self.calls)

    async def test_body_limits_and_malformed_requests(self):
        await self.a.get(PREFIX + "catalog")
        url = PREFIX + "try?ids=1"
        for headers, status in (({"Content-Type": "text/plain"}, 415), ({"Content-Encoding": "gzip"}, 415),
                                ({"Content-Length": str(adapter.MAX_FILE+1)}, 413)):
            response = await self.a.post(url, headers={**JPEG, **headers}, content=b"x")
            self.assertEqual(response.status_code, status)
        self.assertEqual((await self.a.post(url, headers=JPEG, content=b"")).status_code, 400)

        async def chunks():
            yield b"ab"
            yield b"cd"

        with patch.object(adapter, "MAX_FILE", 3):
            response = await self.a.post(url, headers=JPEG, content=chunks())
            self.assertEqual(response.status_code, 413)
        headers = {"Origin": SITE, "Content-Type": "application/json"}
        for body, status in ((b"{", 400), (b"[]", 403), (b"x"*4097, 413)):
            response = await self.a.post(PREFIX + "action", headers=headers, content=body)
            self.assertEqual(response.status_code, status)
        self.assertFalse(self.calls)

    async def test_retake_and_upstream_outage(self):
        await self.a.get(PREFIX + "catalog")
        url = PREFIX + "try?ids=1"
        response = await self.a.post(url, content=b"retake", headers=JPEG)
        self.assertEqual(response.status_code, 400)
        self.assertEqual((await self.a.get(PREFIX + "health")).json()["retakes"], {"bad_pose": 1})
        response = await self.a.post(url, content=b"offline", headers=JPEG)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private-host", response.text)
        self.assertEqual(response.headers["cross-origin-resource-policy"], "same-origin")


if __name__ == "__main__":
    unittest.main()
