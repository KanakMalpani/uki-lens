"""Private, loopback-only UI and API. Session IDs are bearer capabilities."""
from collections import Counter, OrderedDict, deque
from email.parser import BytesHeaderParser
import json
from pathlib import Path
from time import monotonic

import cv2 as cv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from .catalog import product_front
from .evaluation import _percentile
from .face import Reject
from .lineage import attach_evidence
from .verify import allow_action, allow_selection, review_reason

WEB = Path(__file__).resolve().parents[1] / "web"
MAX_BYTES = 15_000_000
MAX_METADATA = 16_384
MAX_SESSIONS = 128
MAX_RECENT = 32
RETAKE_CODES = frozenset({
    "invalid_photo", "missing_view", "no_face", "too_far", "glare", "too_dark",
    "low_contrast", "blur", "multiple_faces", "pose", "clipped", "obstruction",
    "front_pose", "wrong_side", "duplicate", "identity",
})
TTL = 30 * 60


class Action(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    session: str
    pid: str
    action: str
    consent: bool = False


def _demo_settings(path, frames):
    """Read local display preferences without changing catalogue membership."""
    defaults = list(frames)[:10]
    if path is None:
        return defaults, []
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return defaults, []
    if not isinstance(data, dict):
        return defaults, []
    picks = data.get("picks")
    if not (isinstance(picks, list) and 1 <= len(picks) <= 10
            and all(isinstance(pid, str) and pid in frames for pid in picks)
            and len(set(picks)) == len(picks)):
        picks = defaults
    preferred = data.get("preferred")
    if not (isinstance(preferred, list) and all(isinstance(s, str) for s in preferred)):
        preferred = []
    return picks, preferred


def samples_under(root, preferred=()):
    directory = root / "AI Characters"
    if not directory.is_dir() or directory.resolve() != directory:
        return {}
    files = [p for p in directory.rglob("*")
             if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
             and p.is_file() and p.resolve() == p and p.stat().st_size <= MAX_BYTES]
    # Preferences only rank discovered files. Never open paths from settings.
    rank = {stem: i for i, stem in enumerate(preferred)}
    files.sort(key=lambda p: (rank.get(p.stem, len(preferred)), p))
    return {str(i): path for i, path in enumerate(files)}


async def read_body(request, limit):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, f"Request exceeds {limit} bytes.")
        data.extend(chunk)
    return bytes(data)


def read_views(content_type, body):
    """Parse browser FormData in memory. Only MIME headers go through email."""
    invalid = "Upload one front, left and right photo."
    if len(content_type) > 1024 or "\r" in content_type or "\n" in content_type:
        raise Reject(invalid)
    parser = BytesHeaderParser()
    envelope = parser.parsebytes(b"Content-Type: " + content_type.encode("latin1"))
    boundary = envelope.get_boundary()
    if not boundary or len(boundary) > 70 or not boundary.isascii() or not boundary.isprintable():
        raise Reject(invalid)
    marker = b"--" + boundary.encode("ascii")
    parts = body.split(b"\r\n" + marker, 4)
    if (len(parts) != 4 or parts[-1] not in (b"--", b"--\r\n")
            or not parts[0].startswith(marker + b"\r\n")):
        raise Reject(invalid)
    parts[0] = parts[0][len(marker):]
    views = {}
    for part in parts[:3]:
        end = part.find(b"\r\n\r\n", 2, MAX_METADATA)
        if end < 0 or not part.startswith(b"\r\n"):
            raise Reject(invalid)
        headers = parser.parsebytes(part[2:end])
        slot = headers.get_param("name", header="content-disposition")
        if (headers.defects or len(headers.get_all("content-disposition", [])) != 1
                or headers.get_content_disposition() != "form-data"
                or not headers.get_filename() or "content-transfer-encoding" in headers
                or slot not in ("front", "left", "right") or slot in views):
            raise Reject(invalid)
        if len(part) - end - 4 > MAX_BYTES:
            raise HTTPException(413, f"Each photo must be at most {MAX_BYTES} bytes.")
        views[slot] = part[end + 4:]
        if not views[slot]:
            raise Reject(invalid)
    if len(body) - sum(map(len, views.values())) > MAX_METADATA:
        raise HTTPException(413, "Upload metadata too large.")
    return views


def recent_summary(recent):
    """One latency per reported batch, one outcome per requested frame."""
    requested = sum(r["requested"] for r in recent)
    completed = sum(r["passed"] for r in recent)
    wall = [r["wall_seconds"] for r in recent if r["wall_seconds"] is not None]
    # Charge failed attempts too, without treating an unpriced report as free.
    costs = [r["paise"] for r in recent]
    mean = round(sum(costs) / completed, 5) if completed and None not in costs else None
    return dict(limit=MAX_RECENT, requests=len(recent), requested_sets=requested,
                completed_sets=completed, rejected_sets=requested-completed,
                accepted_rate=completed/requested if requested else None,
                engine_requests=len(wall), p50_seconds=_percentile(wall, .50),
                p95_seconds=_percentile(wall, .95), paise_per_completed_set=mean,
                budget_checked_sets=sum(r["budget_checked_sets"] for r in recent),
                budget_violations=sum(r["budget_violations"] for r in recent))


def create_app(engine, *, settings: Path | None = None):
    app = FastAPI(openapi_url=None)
    preview = getattr(engine, "temple_preview", False)
    picks, preferred = _demo_settings(settings, engine.frames)
    samples = samples_under(engine.root, preferred)
    deep = preview and getattr(engine,"deep_preview",False)
    if deep:
        from .deep_api import mount_deep
        mount_deep(app,engine)
    # Sessions and diagnostics live on the event loop, never on inference workers.
    sessions = OrderedDict()
    counts = dict(requests=0, completed_sets=0, rejected_sets=0, allowed_actions=0, denied_actions=0)
    retakes = Counter()
    recent = deque(maxlen=MAX_RECENT)

    def record(mode, requested, passed, seconds, code=None, report=None):
        # One entry per request, one set per valid pick. Never retain the report.
        wall, paise = None, 0
        checked = violations = 0
        if report is not None:
            paise = report.get("total_paise")
            if report.get("total_seconds") is not None:
                seconds = report["total_seconds"]
                wall = round(seconds + report.get("queue_seconds", 0), 5)
                # All frames wait for the batch. Cost is per frame, never batch total.
                for row in report["results"]:
                    if row.get("paise") is not None:
                        checked += 1
                        violations += int(wall > 20 or row["paise"] > 20)
        reason = "" if requested and passed == requested else "product_check"
        if code == "busy":
            reason = "busy"
        elif code is not None:
            reason = code if isinstance(code, str) and code in RETAKE_CODES else "invalid_photo"
            retakes[reason] += 1
        counts["requests"] += 1
        counts["completed_sets"] += passed
        counts["rejected_sets"] += requested - passed
        recent.appendleft(dict(mode=mode, seconds=round(seconds, 5), paise=paise,
                               wall_seconds=wall, budget_checked_sets=checked,
                               budget_violations=violations,
                               passed=passed, requested=requested, reason=reason))

    def expire():
        now = monotonic()
        while sessions and next(iter(sessions.values()))["expires"] <= now:
            sessions.popitem(last=False)

    @app.middleware("http")
    async def private(request, call_next):
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        site = request.headers.get("sec-fetch-site")
        try:
            local = request.url.hostname in {"localhost", "127.0.0.1", "::1", "testserver"}
            if (not local or site not in (None, "same-origin", "none")
                    or origin not in (None, f"{request.url.scheme}://{host}")):
                response = JSONResponse({"detail": "Local requests only."}, status_code=403)
            else:
                response = await call_next(request)
        except Exception:
            response = JSONResponse({"detail": "Unable to process this request."}, status_code=500)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.get("/")
    def index():
        if preview:
            tags = '<link rel="stylesheet" href="/temples.css"><script defer src="/temples.js"></script>'
            if deep:
                tags += '<link rel="stylesheet" href="/deep-turns.css"><script defer src="/deep-turns.js"></script>'
            return HTMLResponse((WEB / "index.html").read_text(encoding="utf8").replace("</head>",tags+"</head>"))
        return FileResponse(WEB / "index.html")

    if preview:
        @app.get("/temples.js")
        def temple_script():
            return FileResponse(WEB / "temples.js", media_type="text/javascript")

        @app.get("/temples.css")
        def temple_style():
            return FileResponse(WEB / "temples.css", media_type="text/css")

        @app.get("/api/temple/{pid}")
        def temple_photo(pid: str):
            from .catalog import crop
            frame = engine.frames.get(pid)
            if frame and frame.temple and frame.temple.resolve() == frame.temple:
                try:
                    side = crop(frame.temple)
                    ok, jpeg = cv.imencode(".jpg",side,[cv.IMWRITE_JPEG_QUALITY,97])
                    if ok:
                        return Response(jpeg.tobytes(),media_type="image/jpeg")
                except (OSError, Reject, cv.error):
                    pass
            raise HTTPException(404,"Side photo unavailable.")

    @app.get("/style.css")
    def style():
        return FileResponse(WEB / "style.css", media_type="text/css")

    @app.get("/app.js")
    def script():
        return FileResponse(WEB / "app.js", media_type="text/javascript")

    @app.get("/api/catalog")
    def catalog():
        return dict(frames=[dict(pid=f.pid, width=f.width, label=f.label, label_kind=f.label_kind,
                                 band=f.band, temple_length_mm=f.temple_length_mm)
                            for f in engine.frames.values()],
                    picks=picks,
                    default_profile="economy" if getattr(engine,"economy",False) else "standard",
                    samples=[dict(id=i, label=f"Sample {int(i)+1}") for i in samples],
                    hardware=engine.vision.studio.hardware)

    @app.get("/api/health")
    async def health(request: Request):
        if not request.client or request.client.host not in {"127.0.0.1", "::1"}:
            raise HTTPException(403, "Local requests only.")
        response = dict(**counts, retakes=dict(retakes), recent=list(recent), summary=recent_summary(recent))
        if getattr(engine, "product_memory", None) is not None:
            evidence = await run_in_threadpool(engine.product_memory.summary)
            pending = len(evidence.pop("pending_pids"))
            response["product_memory"] = dict(evidence, pending=pending)
        return response

    @app.get("/api/frame/{pid}")
    def thumbnail(pid: str):
        frame = engine.frames.get(pid)
        if not frame:
            raise HTTPException(404, "Unknown frame.")
        try:
            image = product_front(frame)
            scale = min(1, 320 / max(image.shape[:2]))
            image = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
            ok, jpeg = cv.imencode(".jpg", image)
            if not ok:
                raise Reject()
        except (OSError, Reject, cv.error):
            raise HTTPException(404, "Thumbnail unavailable.")
        return Response(jpeg.tobytes(), media_type="image/jpeg")

    @app.post("/api/try")
    async def try_on(request: Request, ids: str = "", sample: str | None = None,
                     profile: str | None = None, wide: bool = False):
        start = monotonic()
        content_type = request.headers.get("content-type", "")
        multipart = content_type.partition(";")[0].strip().lower() == "multipart/form-data"
        mode = "three" if multipart else "single"
        selected = ids.split(",", 10)
        requested = 0
        try:
            if profile not in (None,"standard","economy"):
                raise Reject("Choose Standard or Economy.")
            options = {} if profile is None else {"economy":profile == "economy"}
            allow_selection(selected, engine.frames)
            requested = len(selected)
            if wide:
                if not preview or multipart or requested != 1:
                    raise Reject("Wider turns require the local preview, one front photo and one frame.")
                options["wide"] = True
            if multipart and sample is not None:
                raise Reject("Choose one sample or upload photos.")
            blob = await read_body(request, 3 * MAX_BYTES + MAX_METADATA if multipart else MAX_BYTES)
            if sample is not None:
                if blob or sample not in samples:
                    raise Reject("Choose one sample or upload a photo.")
                blob = await run_in_threadpool(samples[sample].read_bytes)
            if not blob:
                raise Reject("Choose a sample or upload a photo.")
            if multipart:
                views = await run_in_threadpool(read_views, content_type, blob)
                front = views.pop("front")
                del blob
                report = await run_in_threadpool(engine.run, front, selected, images=True, sides=views, **options)
            else:
                report = await run_in_threadpool(engine.run, blob, selected, images=True, **options)
        except HTTPException:
            record(mode, requested, 0, monotonic()-start, "invalid_photo")
            raise
        except Reject as exc:
            record(mode, requested, 0, monotonic()-start, exc.code if requested else None)
            if exc.code == "busy":
                return JSONResponse(dict(detail=str(exc)), status_code=503, headers={"Retry-After":"2"})
            if not requested:
                return JSONResponse(dict(detail=str(exc)), status_code=400)
            return JSONResponse(dict(detail=str(exc), slot=getattr(exc, "slot", "front"),
                                     code=getattr(exc, "code", "invalid_photo")), status_code=400)

        rows = []
        for row in report["results"]:
            if row["pid"] in selected:
                fit = row.get("fit", {})
                frame = engine.frames[row["pid"]]
                if fit:
                    # Recheck the actual catalogue at the action boundary.
                    # A display label cannot grant a size action.
                    fit["band"] = None
                    if frame is not None:
                        fit.update(catalogue_label=frame.label, label_kind=frame.label_kind,
                                   temple_length_mm=frame.temple_length_mm)
                        if fit.get("source") == "catalog" and frame.width is not None:
                            fit["band"] = frame.band
                rows.append(dict(pid=row["pid"], passed=row["passed"],
                                 review=review_reason(report.get("face", {}),row),
                                 fit=dict(source=fit.get("source"), band=fit.get("band"))))
        if wide:
            report["wide"] = True
            report.pop("session",None)
            record("wide", requested, sum(r["passed"] for r in rows), monotonic()-start,
                   report.get("retake",{}).get("code"), report)
            return await run_in_threadpool(JSONResponse, report)
        attach_evidence(report, mode, rows)
        response = await run_in_threadpool(JSONResponse, report)
        expire()
        if len(sessions) >= MAX_SESSIONS:
            sessions.popitem(last=False)
        sessions[report["session"]] = dict(results=rows, cart=[], expires=monotonic()+TTL)
        retake = report.get("retake")
        passed = len({row["pid"] for row in rows if row["passed"]})
        record(mode, requested, passed, monotonic()-start,
               retake.get("code", "invalid_photo") if retake else None, report)
        return response

    @app.post("/api/action")
    async def action(request: Request):
        try:
            item = Action.model_validate_json(await read_body(request, 4096))
            expire()
            session = sessions.get(item.session)
            if session is None:
                raise HTTPException(403, "Unknown or expired session. Try on again.")
            allow_action(item.action, item.pid, session, item.consent)
        except ValidationError:
            counts["denied_actions"] += 1
            raise HTTPException(400, "Invalid action request.")
        except HTTPException:
            counts["denied_actions"] += 1
            raise
        except Reject as exc:
            counts["denied_actions"] += 1
            raise HTTPException(403, str(exc))
        cart = session["cart"]
        if item.action == "review":
            next(r for r in session["results"] if r["pid"] == item.pid)["approved"] = True
        if item.action == "cart" and item.pid not in cart:
            cart.append(item.pid)
        counts["allowed_actions"] += 1
        return dict(ok=True, cart=cart)

    return app
