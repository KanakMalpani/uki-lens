"""GPU handoff checks. No CUDA, public tunnel or live website required."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from hosted import gpu_adapter, gpu_session


class HandoffTests(unittest.IsolatedAsyncioTestCase):
    site = "https://shop.vercel.app"

    def test_manual_is_default_and_timed_mode_remains_available(self):
        args = gpu_session.parse_args(["--site", self.site, "--state", "example"])
        self.assertEqual(gpu_session.limits(args.minutes), (None, None))
        with patch.object(gpu_session.time, "time", return_value=100), \
                patch.object(gpu_session.time, "monotonic", return_value=40):
            self.assertEqual(gpu_session.limits(2), (220000, 160))

    async def test_host_lives_past_two_hours_but_visitor_permissions_expire(self):
        def catalogue(request):
            return httpx.Response(200, json=dict(picks=["1"], frames=[dict(pid="1")],
                                  default_profile="economy", hardware="private device"))
        async with httpx.AsyncClient(base_url="http://worker",transport=httpx.MockTransport(catalogue)) as client:
            app = await gpu_adapter.make_adapter(client,"private",self.site,None,instance="public-id")
            async with httpx.AsyncClient(base_url=self.site,transport=httpx.ASGITransport(app=app)) as web:
                with patch.object(gpu_adapter, "monotonic", return_value=1) as now:
                    self.assertEqual((await web.get("/private/api/catalog")).status_code, 200)
                    now.return_value = 86401
                    self.assertEqual((await web.get("/private/api/health")).status_code, 403)
                    response = await web.get("/private/api/catalog")
                    self.assertEqual(response.json()["gpu_instance"], "public-id")
                    self.assertNotIn("private", response.text)
                    self.assertEqual((await web.get("/private/api/health")).status_code, 200)
                    self.assertEqual((await web.get("/wrong/api/catalog")).status_code, 404)

    async def test_manual_stop_retires_the_route_and_terminates_only_owned_processes(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            args = gpu_session.parse_args(["--site",self.site,"--state",temp])
            reader = asyncio.StreamReader()
            reader.feed_data(b"https://test-only.trycloudflare.com\nRegistered tunnel connection\n")
            proc = SimpleNamespace(stdout=reader, returncode=None, wait=AsyncMock())
            def stop():
                proc.returncode = 0
                reader.feed_eof()
            proc.terminate = stop
            server = SimpleNamespace(started=True, serve=AsyncMock(side_effect=lambda: None))
            async def listen():
                while not getattr(server, "should_exit", False):
                    await asyncio.sleep(.01)
            server.serve = listen
            with patch.object(gpu_session, "make_adapter", new_callable=AsyncMock) as adapter, \
                    patch.object(gpu_session.uvicorn,"Server",return_value=server), \
                    patch.object(asyncio,"create_subprocess_exec",return_value=proc):
                task = asyncio.create_task(gpu_session.serve(args, folder, None))
                try:
                    for _ in range(60):
                        if (folder/"route.json").exists() or task.done():
                            break
                        await asyncio.sleep(.05)
                    route = json.loads((folder/"route.json").read_text())
                    self.assertIsNone(route["until"])
                    self.assertEqual(route["instance"],adapter.call_args.kwargs["instance"])
                    self.assertEqual(route["site"],self.site)
                    self.assertRegex(route["base"],r"^https://test-only\.trycloudflare\.com/[a-f0-9]{64}$")
                finally:
                    await gpu_session.main(gpu_session.parse_args(["--state",temp,"--stop"]))
                    await asyncio.wait_for(task,4)
                self.assertFalse((folder/"route.json").exists())
                self.assertTrue(server.should_exit)
                proc.wait.assert_awaited_once()
