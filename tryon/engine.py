"""One selfie or three real views. No user photos cached across requests."""
import base64
import math
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from uuid import uuid4

import cv2 as cv
import numpy as np

from .assets import ensure_assets
from .catalog import catalog, cutout
from .face import Vision, Reject, read_photo, display_light, map_views
from .eye_light import enhance_eyes
from .product_memory import ProductMemory, source_digest
from .render import fit, render, rim_source, bridge_fit
from .verify import allow_selection, check_portraits, inspect


def price(seconds, hourly_usd=1.861, inr_per_usd=92.41):
    """Estimated marginal cloud paise at a configurable hourly rate."""
    return seconds * hourly_usd * inr_per_usd / 36


def encode(image):
    ok, data = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise Reject("Unable to encode this portrait.")
    return base64.b64encode(data).decode("ascii")


class Engine:
    temple_preview = False
    product_memory = None
    economy = False

    def __init__(self, root, sizes=None, hourly_usd=1.861, *, product_memory_path=None, economy=False, cpu=False):
        if not math.isfinite(hourly_usd) or hourly_usd <= 0:
            raise ValueError("Hourly rate must be positive")
        self.hourly = hourly_usd
        self.economy = economy
        self.profile_quality = True
        self.recover_profiles = True
        self.root, self.frames = catalog(root,sizes)
        self.vision = Vision(ensure_assets(),cpu=True) if cpu else Vision(ensure_assets())
        self.lock = threading.Lock()
        # Keep one active inference and at most five short-lived waiters.
        # Reject excess work before decoding or allocating model tensors.
        self.admission = threading.BoundedSemaphore(6)
        self.assets = OrderedDict()
        if product_memory_path is not None:
            self.product_memory = ProductMemory(product_memory_path)

    def product(self, frame, *, fresh=False):
        # Catalogue imports can preserve timestamps and byte counts. Bind the
        # cutout to the ordered front, temple and alternate photo contents.
        revision = source_digest(frame)
        if revision is None:
            raise OSError("Catalogue photos unavailable")
        key = (frame.pid, revision)
        if fresh:
            self.assets.pop(key, None)
        if key in self.assets:
            self.assets.move_to_end(key)
            return self.assets[key], True
        asset = cutout(frame)
        # Do not cache a mixed cutout if files changed during extraction.
        if source_digest(frame) != revision:
            raise OSError("Catalogue photos changed during extraction")
        self.assets[key] = asset
        if len(self.assets)>20:
            self.assets.popitem(last=False)
        return asset, False

    def deep_turn(self, blob, pid, target, sides=None, *, complete=False):
        if not sides or set(sides) != {"right", "left"} or not all((blob, *sides.values())):
            raise Reject("Add front, right and left photos for a profile preview.", "three_required")
        if len({blob, *sides.values()}) != 3:
            raise Reject("Choose three distinct photos.", "duplicate")
        return self._profile_run(blob, pid, target, sides, complete=complete)

    def _profile_run(self, blob, pid, target, sides=None, *, complete=False):
        from .deep import preview
        allow_selection([pid],self.frames)
        if not getattr(self,"deep_preview",False) or target not in (60,65):
            raise Reject("Unavailable angle.")
        if not self.admission.acquire(blocking=False):
            raise Reject("Studio busy. Try again shortly.","busy")
        try:
            if not self.lock.acquire(timeout=20):
                raise Reject("Studio busy. Try again shortly.","busy")
            try:
                return preview(self,blob,pid,target,sides,complete=complete)
            finally:
                self.lock.release()
        finally:
            self.admission.release()

    def warmup(self):
        # Paid for once at server startup. No dataset image used.
        self.vision.studio.turns(np.full((640,640,3),128,np.uint8),True)
        self.vision.cleaner.warmup()
        if (self.economy or getattr(self,"profile_quality",False)) and getattr(self,"deep_preview",False) and self.vision.studio.device=="cuda":
            self.vision.readers()
            self.vision.profile_readers()

    def run(self, blob, ids, dim=False, images=False, sides=None, *, economy=None, wide=False):
        allow_selection(ids, self.frames)
        if sides is not None and (not isinstance(sides,dict) or set(sides)!={"left","right"}):
            raise Reject("Choose one front photo, or front, left and right photos.", "missing_view")
        requested = time.perf_counter()
        if not self.admission.acquire(blocking=False):
            raise Reject("Studio busy. Please try again in a moment.", "busy")
        try:
            # Queue time counts against the same 20 s end-to-end deadline.
            if not self.lock.acquire(timeout=6):
                raise Reject("Studio busy. Please try again in a moment.", "busy")
            try:
                if economy is None:
                    economy = self.economy
                if economy:
                    with ThreadPoolExecutor(max_workers=2) as workers:
                        return self._run(blob, ids, dim, images, requested, sides, workers, wide=wide)
                return self._run(blob, ids, dim, images, requested, sides, wide=wide)
            finally:
                self.lock.release()
        finally:
            self.admission.release()

    def _run(self, blob, ids, dim, images, requested, sides, workers=None, *, wide=False):
        start = time.perf_counter()
        trace, results = [], []
        report = dict(session=uuid4().hex, hardware=self.vision.studio.hardware,
                      profile="economy" if workers else "standard",
                      mode="three" if sides is not None else "single",
                      projected_usd_per_hour=self.hourly, inr_per_usd=92.41,
                      queue_seconds=round(start-requested,5),face={}, trace=trace, results=results)
        def cost(t):
            return round(price(t,self.hourly),5)

        @contextmanager
        def step(stage, pid=None):
            before = time.perf_counter()
            try:
                yield
            finally:
                elapsed = time.perf_counter()-before
                trace.append(dict(stage=stage,pid=pid,seconds=round(elapsed,5),paise=cost(elapsed)))

        def prepare(image, **options):
            if workers:
                *prepared, masks = self.vision.prepare(image, return_masks=True, workers=workers, **options)
                return (*prepared, {"front_masks": masks})
            return (*self.vision.prepare(image, **options), {})

        # Both normal and parallel preparation must target the same pose.
        turn = {"turn_degrees": 37.} if wide and sides is None else {}
        pending = evidence = None
        slot = "front"
        try:
            with step("Input and face checks"):
                photo = read_photo(blob)
                if dim:
                    photo = cv.convertScaleAbs(photo, alpha=.38)
                if workers:
                    # A single catalogue job can overlap the face checks and
                    # GPU. All timing is wall time, including rejected work.
                    if self.product_memory is not None:
                        evidence = self.product_memory.route(ids[0])
                    fresh = evidence is not None and evidence["route"] == "fresh"
                    pending = workers.submit(self.product,self.frames[ids[0]],fresh=fresh)
                base, p, ref, report["face"], masks = (prepare(photo,allow_turn=True,**turn)
                                                       if sides is None else prepare(photo))
            if workers:
                trace[-1]["overlap"] = (["First catalogue cutout", "Neural turns"]
                    if masks["front_masks"].turns is not None else ["First catalogue cutout"])
            if sides is None:
                synthesis = dict(masks,workers=workers) if workers else {}
                with step("Neural turns and studio segmentation"):
                    views, source = self.vision.portraits(base,p,ref,**synthesis,**turn)
                # For an already frontal input, another pass with the same
                # source and target angles would produce identical views.
                weak_turn = views[1].angle > -17 or views[2].angle < 17
                if (weak_turn and abs(views[0].angle)<=9
                        and views[0].identity>=.65 and cost(time.perf_counter()-start)<10):
                    with step("Retry weak turn from verified front"):
                        try:
                            self.vision.recover_turn(source,views,ref,boost=source is base,workers=workers)
                        except (Reject,cv.error):
                            # Keep the first views for the original pose and identity checks.
                            pass
            else:
                with step("Verify supplied front"):
                    front = self.vision.portrait(base,ref,**masks)
                    if abs(front.angle)>9:
                        raise Reject("Look directly at the camera for the front photo.", "front_pose")
                    views = [front]
                    report["face"]["sides"] = {}
                for slot,sign in (("right",-1),("left",1)):
                    with step("Verify supplied "+slot):
                        if sides[slot]==blob or (slot=="left" and sides["left"]==sides["right"]):
                            raise Reject("This photo was already used. Take a different view.", "duplicate")
                        side = read_photo(sides[slot])
                        if dim:
                            side = cv.convertScaleAbs(side,alpha=.38)
                        aligned, _, _, info, side_masks = prepare(side,turned=True)
                        view = self.vision.portrait(aligned,ref,**side_masks)
                        if not 12 <= sign*view.angle <= 40:
                            raise Reject(f"Turn your head about 25° to your {slot}. Keep both eyes visible.", "wrong_side")
                        if not math.isfinite(view.identity) or view.identity<.48:
                            raise Reject("Use the same person as the front photo in similar lighting.", "identity")
                        views.append(view)
                        report["face"]["sides"][slot] = info
                slot = "front"
            with step("Portrait verification"):
                info = report["face"]
                if sides is None:
                    info["front_source"] = "aligned" if source is base else "generated"
                else:
                    info["front_source"] = "aligned"
                def verify_display(i,reader):
                    name,view = ("front","right","left")[i],views[i]
                    if view.image is None:
                        return
                    capture = info if not i or sides is None else info["sides"][name]
                    generated = sides is None and (i>0 or source is not base)
                    shown = display_light(view.image,capture,generated)
                    shown = enhance_eyes(shown,view.points,capture)
                    if view.identity is None or shown is not view.image:
                        view.identity = float(ref @ reader.feature(shown,view.points))
                        view.image = shown
                map_views(self.vision,workers,verify_display)
                report["face"]["angles"] = [round(v.angle,1) for v in views]
                report["face"]["similarity"] = [round(v.identity,4) for v in views]
                check_portraits(views)
        except (Reject,cv.error) as exc:
            if pending is not None:
                wait([pending])
            reason = str(exc) if isinstance(exc,Reject) else "Photo analysis failed."
            if sides is not None and slot=="front":
                slot = getattr(exc,"slot","front")
            report["retake"] = dict(slot=slot, code=getattr(exc,"code","invalid_photo"),message=reason)
            elapsed = time.perf_counter()-start
            results.extend(dict(pid=pid,passed=False,reason=reason,views=[],seconds=round(elapsed+start-requested,5),
                                paise=cost(elapsed/len(ids))) for pid in ids)
            report.update(total_seconds=round(elapsed,5),total_paise=cost(elapsed),loaded_per_delivered_paise=None)
            return report

        shared = time.perf_counter()-start
        for pid in ids:
            frame_start = time.perf_counter()
            row = dict(pid=pid,passed=False,reason="",views=[])
            results.append(row)
            errors = []
            fresh = False
            try:
                with step("Catalogue cutout and fit",pid):
                    frame = self.frames[pid]
                    if self.product_memory is not None:
                        if pending is None:
                            evidence = self.product_memory.route(pid)
                        row["product_memory"] = evidence
                        fresh = evidence["route"] == "fresh"
                    if pending is not None:
                        job, pending = pending, None
                        row["prepared_in_parallel"] = True
                        asset, row["asset_cached"] = job.result()
                    else:
                        asset, row["asset_cached"] = self.product(frame, fresh=fresh)
                    measure = fit(views[0], frame)
                    seat = bridge_fit(views[0],asset[1],measure)
                    if seat:
                        measure["bridge_fit"] = seat
                    row.update(fit=measure,temple_texture=asset[3] is not None)
                with step("Three frame projections",pid):
                    prepared = rim_source(asset[0],asset[1])
                    from .temple import side_layers
                    panel, accent = side_layers(frame,asset[3])
                    def project(i,_reader):
                        return render(views[i],asset,measure,views[0],prepared=prepared,
                                      inspect_temple=self.temple_preview,panel=panel,accent=accent)
                    renders = map_views(self.vision,workers,project)
                with step("Final image verification",pid):
                    def verify_output(i,reader):
                        return inspect(reader,ref,views[i],renders[i],measure)
                    for metrics, problems in map_views(self.vision,workers,verify_output):
                        row["views"].append(metrics)
                        errors.extend(problems)
                if errors:
                    raise Reject(" ".join(dict.fromkeys(errors)))
                with step("Encode three views",pid):
                    encoded = [encode(o.image) for o in renders]
                    if self.temple_preview and images:
                        details = [encode(o.temple_detail) if o.temple_detail is not None else None
                                   for o in renders[1:]]
            except Reject as exc:
                row["reason"] = str(exc)
                if self.product_memory is not None:
                    errors.append(str(exc))
            except (OSError,cv.error):
                row["reason"] = "Could not process the catalogue photographs."
            if self.product_memory is not None:
                with step("Product regression check",pid):
                    self.product_memory.finish(frame, evidence, extraction_failed="asset_cached" not in row,
                                               errors=errors, verified=not row["reason"] and len(row["views"])==3)
            now = time.perf_counter()
            marginal = shared/len(ids) + now-frame_start
            row.update(seconds=round(now-requested,5),paise=cost(marginal),
                       loaded_paise=cost(marginal/.60),single_frame_paise=cost(shared+now-frame_start))
            if now-requested>20 or price(marginal,self.hourly)>20:
                row["reason"] = row["reason"] or "Exceeded the three-view time or cost budget."
            row["passed"] = not row["reason"]
            if images and row["passed"]:
                row["images"] = encoded
                if self.temple_preview:
                    report.setdefault("temples",{})[pid] = dict(details=details,
                        panel=all(o.panel_visible for o in renders[1:]),photo=bool(frame.temple))
        total = time.perf_counter()-start
        report.update(total_seconds=round(total,5),total_paise=cost(total))
        # The HTTP response is a single batch. Earlier frames also wait for it.
        if time.perf_counter()-requested>20:
            report.pop("temples",None)
            for row in results:
                row.pop("images",None)
                row.update(passed=False,reason=row["reason"] or "Batch exceeded 20 seconds.")
        delivered = sum(row["passed"] for row in results)
        report["loaded_per_delivered_paise"] = cost(total/.60/delivered) if delivered else None
        return report
