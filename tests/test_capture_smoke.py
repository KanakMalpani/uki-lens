import io
import json
import unittest
from contextlib import redirect_stdout
from email.parser import BytesParser
from unittest.mock import patch

import httpx
from PIL import Image

from eval import capture_smoke as smoke


def report(mode, ids, code=None, slot="front"):
    rows = [dict(pid=pid, passed=code is None, paise=3.5,
                 images=[] if code else ["private portrait"]*3) for pid in ids]
    data = dict(session="private token", results=rows, mode=mode, total_seconds=.72,
                total_paise=3.5*len(ids), face={"private": "landmarks"})
    if code:
        data["retake"] = dict(code=code, slot=slot, message="private reason")
    return data


class CaptureSmokeTests(unittest.TestCase):
    def test_wrong_profile_cannot_count_as_economy(self):
        def respond(request):
            self.assertEqual(request.url.params["profile"],"economy")
            return httpx.Response(200,json=dict(report("single",["1"]),profile="standard"))
        with httpx.Client(base_url="http://127.0.0.1",transport=httpx.MockTransport(respond)) as client:
            result = smoke.run_case(client, ["1"], "normal", {"front":b"photo"}, (), profile="economy")
        self.assertFalse(result["ok"])

    def test_full_run_in_memory(self):
        photos = [Image.new("RGB", (160, 160), (color, 0, 0)) for color in (100, 120, 200)]
        photos[0].putpixel((0, 0), (255, 255, 255))
        expected = [None]*6 + ["duplicate", "wrong_side", "too_far", "no_face", "blur", "invalid_photo"]
        calls = []

        def respond(request):
            index = len(calls)
            self.assertEqual(request.url.host, "127.0.0.1")
            self.assertEqual(request.url.path, "/api/try")
            self.assertEqual(request.url.params["ids"], "1,2")
            self.assertNotIn(b"private", request.content)
            mode = "three" if index in (1, 3, 5, 6, 7) else "single"
            if mode == "three":
                head = ("Content-Type: "+request.headers["content-type"]+"\r\n\r\n").encode()
                parts = BytesParser().parsebytes(head + request.content).get_payload()
                views = {p.get_param("name", header="content-disposition"): p.get_payload(decode=True)
                         for p in parts}
                self.assertEqual(set(views), {"front", "left", "right"})
            else:
                views = {"front": request.content}
            if index < 11:
                images = {k: Image.open(io.BytesIO(v)) for k, v in views.items()}
                calls.append([images[k].getpixel((64, 64))[0] for k in ("front", "left", "right")
                              if k in images])
                if index == 8:
                    self.assertEqual(images["front"].size, (1024, 1024))
                if index == 10:
                    self.assertLess(images["front"].getpixel((0, 0))[0], 255)
            else:
                self.assertEqual(request.content, b"not an image")
                calls.append([])
            return httpx.Response(200, json=report(mode, ["1", "2"], expected[index],
                                                   "right" if mode == "three" else "front"))

        args = ["--front", "private1", "--left", "private2", "--right", "private3", "--ids", "1,2"]
        output = io.StringIO()
        client = httpx.Client
        with patch.object(smoke, "load_photo", side_effect=photos), redirect_stdout(output), \
                patch.object(httpx, "Client", side_effect=lambda **kw: client(
                    transport=httpx.MockTransport(respond), **kw)) as factory:
            self.assertEqual(smoke.main(args), 0)
        self.assertFalse(factory.call_args.kwargs["trust_env"])
        self.assertFalse(factory.call_args.kwargs["follow_redirects"])
        self.assertEqual(calls[:8], [[100], [100, 120, 200], [38], [38, 46, 76],
                                     [135], [135, 162, 255], [100, 120, 100], [100, 200, 120]])
        self.assertNotIn("private", output.getvalue())
        data = json.loads(output.getvalue())
        self.assertEqual(len(data["cases"]), 12)
        self.assertEqual(data["cases"][0]["paise"], 7)
        self.assertEqual(data["cases"][6]["slot"], "right")

    def test_failure_exit_and_no_server_text(self):
        photos = [Image.new("RGB", (128, 128)) for _ in range(3)]
        output = io.StringIO()
        with patch.object(smoke, "load_photo", side_effect=photos), redirect_stdout(output), \
                patch.object(httpx, "Client") as factory:
            post = factory.return_value.__enter__.return_value.post
            post.side_effect = [httpx.ConnectError("private"), httpx.Response(500, text="private"),
                                httpx.Response(200, json={"private": 1})] + [
                httpx.Response(200, json=report("single", ["1"], "private")) for _ in range(9)]
            self.assertEqual(smoke.main(["--front", "f", "--left", "l", "--right", "r", "--ids", "1"]), 1)
        self.assertEqual(json.loads(output.getvalue())["failures"], 12)
        self.assertNotIn("private", output.getvalue())

    def test_unexpected_behavior_fails(self):
        result = {"mode": "single"}
        ids = ["1"]
        for bad in (dict(images=["one"]), dict(passed=False), dict(paise=21)):
            data = report("single", ids)
            data["results"][0].update(bad)
            self.assertFalse(smoke.check(result, data, ids, ()))
        self.assertFalse(smoke.check(result, report("single", ids), ids, ("no_face",)))
        self.assertFalse(smoke.check(result, report("single", ids, "blur"), ids, ("no_face",)))
        self.assertFalse(smoke.check(result, report("single", ids, "no_face", "left"), ids, ("no_face",)))
        leak = report("single", ids, "no_face")
        leak["results"][0]["images"] = ["portrait"]
        self.assertFalse(smoke.check(result, leak, ids, ("no_face",)))
