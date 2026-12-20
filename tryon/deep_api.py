"""Local, opt-in profile inspection. These results never enter the action store."""
import cv2 as cv
from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse

from .face import Reject
from .verify import allow_selection


def mount_deep(app, engine):
    from . import api

    @app.get("/deep-turns.js")
    def deep_script():
        return FileResponse(api.WEB / "deep-turns.js", media_type="text/javascript")

    @app.get("/deep-turns.css")
    def deep_style():
        return FileResponse(api.WEB / "deep-turns.css", media_type="text/css")

    @app.post("/api/profile-turn")
    async def profile_turn(request: Request):
        query = request.query_params
        pid = query.get("ids", "")
        target = query.get("target")
        content_type = request.headers.get("content-type", "")
        multipart = content_type.partition(";")[0].strip().lower() == "multipart/form-data"
        try:
            if (set(query) - {"ids", "target", "sample", "complete"}
                    or len(query.multi_items()) != len(query)
                    or query.get("complete", "0") not in ("0", "1")):
                raise Reject("Unexpected or duplicate preview option.")
            if not pid or "," in pid:
                raise Reject("Choose one frame for the profile preview.")
            allow_selection([pid], engine.frames)
            if target not in ("60", "65"):
                raise Reject("Choose a 60° or 65° target.")
            if not multipart or "sample" in query:
                raise Reject("Add front, right and left photos for a profile preview.", "three_required")
            body = await api.read_body(request, 3 * api.MAX_BYTES + api.MAX_METADATA)
            sides = await run_in_threadpool(api.read_views, content_type, body)
            blob = sides.pop("front")
            if len({blob, *sides.values()}) != 3:
                raise Reject("Choose three distinct photos.", "duplicate")
            options = {"complete": True} if query.get("complete") == "1" else {}
            report = await run_in_threadpool(engine.deep_turn, blob, pid, int(target), sides, **options)
        except Reject as exc:
            if exc.code == "busy":
                return JSONResponse({"detail": str(exc)}, status_code=503, headers={"Retry-After": "2"})
            return JSONResponse(dict(detail=str(exc), code=exc.code, slot=exc.slot), status_code=400)
        except cv.error:
            return JSONResponse(dict(detail="Photo analysis failed.", code="invalid_photo", slot="front"),
                                status_code=400)

        preview = {key: value for key, value in report.items()
                   if key not in {"session", "actions", "eligible_actions"}}
        return await run_in_threadpool(JSONResponse, preview)
