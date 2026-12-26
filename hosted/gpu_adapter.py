"""Allowlisted web adapter. The actual try-on server stays on loopback."""
import asyncio
import json
import re
import secrets
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
from time import monotonic

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.exceptions import HTTPException


COOKIE = "__Host-beyond-lens"
MAX_FILE = 15_000_000
MEDIA = {"image/jpeg", "image/png", "image/webp", "application/octet-stream"}
BROWSER_TTL = 1800


@dataclass
class Visitor:
    expires: float
    calls: deque = field(default_factory=deque)
    sessions: deque = field(default_factory=lambda: deque(maxlen=16))
    recent: deque = field(default_factory=lambda: deque(maxlen=32))
    actions: int = 0
    blocked: int = 0

    def summary(self):
        rows = list(self.recent)
        return dict(requests=len(rows), completed_sets=sum(r['passed'] for r in rows),
                    rejected_sets=sum(r['requested']-r['passed'] for r in rows),
                    allowed_actions=self.actions, denied_actions=self.blocked,
                    recent=rows, retakes=Counter(r["reason"] for r in rows if r["reason"]))


def error(message, status=400):
    return JSONResponse({"detail": message}, status_code=status)


def admit(queue, limit):
    now = monotonic()
    while queue and queue[0] <= now-60:
        queue.popleft()
    if len(queue) >= limit:
        return False
    queue.append(now)
    return True


async def limited_body(request, limit):
    raw = request.headers.get("content-length")
    if raw and (not re.fullmatch("[0-9]{1,9}", raw) or int(raw) > limit):
        raise HTTPException(413, "Please use smaller images.")
    data = bytearray()
    async with asyncio.timeout(45):
        async for chunk in request.stream():
            if len(data)+len(chunk) > limit:
                raise HTTPException(413, "Please use smaller images.")
            data.extend(chunk)
    return bytes(data)


async def make_adapter(upstream: httpx.AsyncClient, route_key, site, deadline, *, profile_host=None,
                       instance=None):
    # Read the opportunity list once. No raw sample endpoints, unrestricted paths,
    # URL redirects, private diagnostics or client-supplied upstream headers.
    source = (await upstream.get("/api/catalog")).raise_for_status().json()
    frames = {x["pid"]: x for x in source["frames"]}
    picks = list(dict.fromkeys([*source["picks"], *frames]))[:10]
    if not picks or not all(re.fullmatch(r"[0-9]{1,16}", p) and p in frames for p in picks):
        raise ValueError("Check the local demo picks.")
    catalog = dict(picks=picks, frames=[frames[p] for p in picks],
                   default_profile=source["default_profile"], samples=[])
    # A public, random launch ID lets the operator verify a handover without
    # disclosing the tunnel address, private route key or device information.
    if instance:
        catalog["gpu_instance"] = instance
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    visitors = OrderedDict()
    tries, actions = deque(), deque()
    slots = asyncio.Semaphore(3)
    catalogue_images = {}

    @app.middleware("http")
    async def check(request: Request, call_next):
        h = request.headers
        path = request.url.path
        if deadline is not None and monotonic() >= deadline:
            result = error("The temporary GPU session ended.", 410)
        elif not path.startswith("/"+route_key+"/api/"):
            result = error("Not found", 404)
        elif (h.get("origin") not in (None,site) or h.get("sec-fetch-site") not in
              (None,"same-origin","none") or (request.method=="POST" and h.get("origin")!=site)):
            result = error("Open this demo from its website.", 403)
        else:
            try:
                result = await call_next(request)
            except Exception:
                result = error("The demo GPU is unavailable. Please retry shortly.", 503)
        result.headers["Cache-Control"] = "private, no-store, max-age=0"
        result.headers["CDN-Cache-Control"] = "no-store"
        result.headers["X-Content-Type-Options"] = "nosniff"
        result.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        return result

    @app.api_route("/{key}/api/{endpoint:path}", methods=["GET","POST"])
    async def dispatch(request: Request, key: str, endpoint: str):
        if key != route_key:
            return error("Not found", 404)
        now = monotonic()
        while visitors and next(iter(visitors.values())).expires <= now:
            visitors.popitem(last=False)
        guest = request.cookies.get(COOKIE)
        visitor = visitors.get(guest)
        read = request.method == "GET"
        q = request.query_params
        deep = endpoint == "profile-turn"
        if endpoint != "try" and not deep and q:
            return error("Unexpected query.")
        if read and endpoint == "catalog":
            if not visitor:
                guest = secrets.token_urlsafe(24)
                if len(visitors) >= 512:
                    visitors.popitem(last=False)
                visitors[guest] = Visitor(now+BROWSER_TTL)
            response = JSONResponse(catalog)
            response.set_cookie(COOKIE, guest, max_age=BROWSER_TTL, httponly=True,
                                samesite="strict", secure=True, path="/")
            return response
        if not visitor:
            return error("Refresh the page to start a new session.", 403)
        if read and endpoint == "health":
            return JSONResponse(visitor.summary())
        kind, _, pid = endpoint.partition("/")
        if read and kind in ("frame", "temple") and pid in picks:
            if endpoint not in catalogue_images:
                image = await upstream.get(f"/api/{kind}/{pid}")
                if image.status_code!=200 or image.headers.get("content-type")!="image/jpeg":
                    return error("Frame unavailable.",404)
                catalogue_images[endpoint] = image.content
            return Response(catalogue_images[endpoint],media_type="image/jpeg")
        if read or endpoint not in ("action","try","profile-turn"):
            return error("Not found",404)
        content = request.headers.get("content-type","")
        media = content.partition(";")[0].strip().lower()
        if request.headers.get("content-encoding") or len(content)>1024:
            return error("Unsupported format.",415)
        if endpoint == "action":
            if media!="application/json" or not admit(actions,180):
                return error("Invalid or busy action.",429)
            body = await limited_body(request,4096)
            try:
                item = json.loads(body)
            except (ValueError, RecursionError):
                return error("Invalid action.")
            if (not isinstance(item,dict) or item.get("session") not in visitor.sessions
                    or item.get("pid") not in picks):
                visitor.blocked += 1
                return error("Please try these frames again.",403)
            result = await upstream.post("/api/action",json=item)
            if result.is_success:
                visitor.actions += 1
            else:
                visitor.blocked += 1
            return JSONResponse(result.json(),status_code=result.status_code)
        ids = q.get("ids","").split(",",10)
        profile = q.get("profile","standard")
        if deep:
            if (set(q)-{"ids","target","complete"} or len(q.multi_items())!=len(q) or
                    q.get("target")!="60" or q.get("complete","1")!="1" or
                    len(ids)!=1 or ids[0] not in picks):
                return error("Choose one listed frame and the 60° profile.")
        elif (set(q)-{"ids","profile","wide"} or len(q.multi_items())!=len(q)
                or q.get("wide","false") not in ("true","false")
                or profile not in ("standard","economy") or len(ids)>10
                or len(set(ids))!=len(ids) or not all(pid in picks for pid in ids)):
            return error("Choose up to ten frames from this shortlist.")
        multi = media=="multipart/form-data"
        if deep and not multi:
            return error("Add front, right and left photos for a 60° preview.")
        wide = q.get("wide") == "true"
        if wide and (multi or len(ids) != 1):
            return error("Wider turns require one front photo and one frame.")
        if not multi and media not in MEDIA:
            return error("Use JPEG, PNG or WebP.",415)
        if slots.locked() or not admit(visitor.calls,12) or not admit(tries,36):
            return error("The demo is busy. Please wait a moment and retry.",429)
        async with slots:
            body = await limited_body(request, 3*MAX_FILE+16384 if multi else MAX_FILE)
            if not body:
                return error("Choose a photo first.")
            if deep:
                # Reuse admission controls and the visitor boundary. No sample
                # lookup, action token, or user-controlled destination.
                params = {"ids":ids[0],"target":"60"}
                if "complete" in q:
                    params["complete"] = "1"
                result = await (profile_host or upstream).post("/api/profile-turn",
                    params=params,headers={"Content-Type":content},content=body)
                del body
                data = result.json()
                if not isinstance(data,dict) or {"session","actions","eligible_actions"} & data.keys():
                    return error("Unexpected profile response.",502)
                if not result.is_success:
                    return JSONResponse({k:data[k] for k in ("detail","code","slot") if k in data},
                                        status_code=result.status_code)
                views = data.get("views")
                if (data.get("pid")!=ids[0] or data.get("target")!=60 or
                        data.get("mode")!="three" or
                        not isinstance(views,list) or len(views)!=2 or
                        not all(isinstance(v,dict) for v in views) or
                        not any(v.get("image") for v in views)):
                    return error("Unexpected profile response.",502)
                fields = ("image","detail","yaw","source","warning")
                preview = dict(pid=ids[0],target=60,mode=data["mode"],
                    seconds=data.get("seconds"),views=[{k:v[k] for k in fields if k in v} for v in views])
                if "complete" in q:
                    front = data.get("front")
                    if (not isinstance(front,dict) or not isinstance(front.get("image"),str)
                            or not front["image"] or data.get("complete") is not all(v.get("image") for v in views)
                            or not isinstance(data.get("review_required"),bool)):
                        return error("Unexpected profile response.",502)
                    preview.update(front={k:front[k] for k in fields if k in front},
                                   complete=data["complete"],review_required=data["review_required"])
                return JSONResponse(preview)
            params = {"ids":",".join(ids),"profile":profile}
            if "wide" in q:
                params["wide"] = q["wide"]
            result = await upstream.post("/api/try",params=params,
                                         headers={"Content-Type":content},content=body)
            del body
            data = result.json()
            # Fail closed against a mismatched loopback build. Inspection
            # must never issue, expose or register an action session.
            rows = data.get("results",[])
            if wide:
                if "session" in data or (result.is_success and (
                        data.get("wide") is not True or len(rows) != 1 or rows[0].get("pid") != ids[0])):
                    return error("Wider turns unavailable.",502)
            elif result.is_success:
                if data.get("wide"):
                    return error("Unexpected preview response.",502)
                visitor.sessions.append(data["session"])
            passed = sum(bool(row["passed"]) for row in rows)
            visitor.recent.appendleft(dict(mode="wide" if wide else "three" if multi else "single",passed=passed,
                requested=len(ids),seconds=data.get("total_seconds",0),paise=data.get("total_paise"),
                reason=(data.get("retake") or {}).get("code") or data.get("code") or ""))
            return Response(result.content,status_code=result.status_code,media_type="application/json")

    return app
