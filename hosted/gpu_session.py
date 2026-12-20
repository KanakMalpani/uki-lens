"""Expose only the restricted adapter. Run until stopped unless --minutes is set."""
import argparse
import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import sys
import time

import httpx
import uvicorn

if __package__:
    from .gpu_adapter import make_adapter
else:
    from gpu_adapter import make_adapter


def limits(minutes):
    if minutes is None:
        return None, None
    return round((time.time()+60*minutes)*1000), time.monotonic()+60*minutes


def save_route(folder, host, key, site, until, instance):
    # This file is a credential. It belongs outside the deployment directory.
    route = folder/"route.json"
    fd = os.open(route, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf8") as stream:
        json.dump(dict(base=host+"/"+key, until=until, site=site, instance=instance), stream)


async def terminate(proc):
    if proc.returncode is not None:
        return
    proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), 10)
    except TimeoutError:
        proc.kill()
        await proc.wait()


async def start_worker(args, folder):
    """Own only a worker that this session starts. Never replace a busy server."""
    import socket
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.upstream_port))
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-u", str(root/"run.py"), "--deep-turns", "--economy",
               "--port", str(args.upstream_port), "--data", str(Path(args.data).resolve())]
    if args.sizes:
        command.extend(["--sizes", str(Path(args.sizes).resolve())])
    worker = await asyncio.create_subprocess_exec(*command, cwd=root)
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
            while worker.returncode is None:
                if (folder/"stop").is_file():
                    raise SystemExit("Stopped during startup.")
                try:
                    res = await client.get(f"http://127.0.0.1:{args.upstream_port}/api/catalog")
                except httpx.ConnectError:
                    await asyncio.sleep(1)
                    continue
                hardware = res.raise_for_status().json().get("hardware")
                if not hardware or hardware == "CPU":
                    raise SystemExit("CUDA unavailable. No tunnel opened.")
                return worker
        raise SystemExit("The local worker exited before startup. Check the catalogue and CUDA.")
    except BaseException:
        await terminate(worker)
        raise


async def main(args):
    folder = Path(args.state).resolve()
    if args.stop:
        if not folder.is_dir():
            raise SystemExit("Unknown GPU state directory.")
        (folder/"stop").touch()
        print("Stop requested. Check the host for Offline.")
        return
    if not args.site or not re.fullmatch(r"https://[a-z0-9-]+\.vercel\.app", args.site):
        raise SystemExit("Use the exact HTTPS Vercel site origin, without a path.")
    if not shutil.which(args.tunnel):
        raise SystemExit("Install cloudflared or specify --tunnel with its executable path.")
    if (args.data and args.profile_port) or (args.sizes and not args.data):
        raise SystemExit("Use --data with optional --sizes, or supply existing server ports.")
    folder.mkdir(mode=0o700, exist_ok=True, parents=True)
    if (folder/"stop").exists() or (folder/"route.json").exists():
        raise SystemExit("Use a new state directory for each GPU session.")
    worker = await start_worker(args, folder) if args.data else None
    try:
        await serve(args, folder, worker)
    finally:
        if worker is not None:
            await terminate(worker)
        print("Offline", flush=True)


async def serve(args, folder, worker):
    key = secrets.token_hex(32)
    instance = secrets.token_hex(16)
    until, deadline = limits(args.minutes)
    profile_port = args.profile_port or args.upstream_port
    async with (
        httpx.AsyncClient(base_url=f'http://127.0.0.1:{args.upstream_port}',timeout=65,trust_env=False) as client,
        httpx.AsyncClient(base_url=f'http://127.0.0.1:{profile_port}',timeout=85,trust_env=False) as profiles,
    ):
        app = await make_adapter(client,key,args.site,deadline,profile_host=profiles,instance=instance)
        server = uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=args.port,log_level="error",
             access_log=False,proxy_headers=False,server_header=False,timeout_graceful_shutdown=8))
        serving = asyncio.create_task(server.serve())
        while not server.started:
            if serving.done():
                raise RuntimeError("Gateway port unavailable.")
            await asyncio.sleep(.1)
        print("Adapter ready",flush=True)
        proc = await asyncio.create_subprocess_exec(shutil.which(args.tunnel),"tunnel",
            "--no-autoupdate","--protocol","http2","--url",f"http://127.0.0.1:{args.port}",
            stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT,
            **({"creationflags":0x08000000} if os.name=="nt" else {}))
        published = False
        async def read_logs():
            nonlocal published
            host = None
            while line:=await proc.stdout.readline():
                text = line.decode(errors="replace")
                match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com\b",text)
                if match:
                    host = match.group(0)
                if not published and host and "Registered tunnel connection" in text:
                    save_route(folder, host, key, args.site, until, instance)
                    published = True
                    note = ("Manual stop only." if until is None else
                            "Auto-stop "+datetime.fromtimestamp(until/1000).isoformat(timespec="seconds"))
                    print("Connected.", note, "Keep route.json private.", flush=True)
                if " ERR " in text:
                    print("Tunnel reported an error. Check connectivity.",flush=True)
        reader = asyncio.create_task(read_logs())
        try:
            while deadline is None or time.monotonic()<deadline:
                if (folder/"stop").is_file():
                    break
                if worker is not None and worker.returncode is not None:
                    raise RuntimeError("The local GPU worker stopped.")
                if reader.done() or proc.returncode is not None or serving.done():
                    raise RuntimeError("The adapter or tunnel stopped.")
                await asyncio.sleep(.5)
        finally:
            server.should_exit=True
            try:
                await terminate(proc)
                await reader
            finally:
                if published:
                    (folder/"route.json").unlink(missing_ok=True)
                await serving


def parse_args(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument("--tunnel",default="cloudflared")
    parser.add_argument("--state",required=True)
    parser.add_argument("--site")
    parser.add_argument("--stop",action="store_true",help="Stop the session identified by --state")
    parser.add_argument("--data",help="Start a dedicated local CUDA worker with this catalogue")
    parser.add_argument("--sizes",help="Optional frame size CSV for the local worker")
    parser.add_argument("--minutes",type=int,choices=range(1,121),metavar="1..120",
                        help="Optional session limit. Omit for manual stop.")
    parser.add_argument("--port",default=18765,type=int)
    parser.add_argument("--upstream-port",default=8776,type=int,help="Loopback try-on server with --temple-preview")
    parser.add_argument("--profile-port",type=int,help="Optional separate loopback server for 60 degree previews")
    return parser.parse_args(argv)


if __name__=="__main__":
    asyncio.run(main(parse_args()))
