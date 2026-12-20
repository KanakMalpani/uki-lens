"""Optional inspection renders. No action tokens or changes to ordinary acceptance."""
import math
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import replace
from itertools import chain
from threading import Lock

import cv2 as cv
import numpy as np

from .engine import encode, price
from .expression import expression_error, match_corner
from .eye_light import enhance_eyes
from .face import Reject, display_light, read_photo, yaw
from .identity_pose import identity_retry, prefer_identity
from .portrait_finish import front_finish, side_finish
from .profile_likeness import eye_error, gaze_drift, shape_error as _shape_error
from .profile_refine import refine_profile
from .render import fit, bridge_fit, render, rim_source
from .temple import side_layers
from .verify import inspect


def _display(vision, image, ref, info, generated, *, masks=None):
    q = vision.portrait(image, None, front_masks=masks)
    q.image = enhance_eyes(display_light(q.image,info,generated),q.points,info)
    q.identity = float(ref @ vision.feature(q.image,q.points))
    if not math.isfinite(q.identity) or q.identity < .48 or not np.isfinite(q.points).all():
        raise Reject("Likeness uncertain. Try a clearer photo.")
    return q


def _close_enough(view, output, measurement, metrics):
    # Profiles hide the second eye. Require actual space inside the visible
    # lens around the near pupil, rather than inferring the hidden pupil.
    px,py = np.rint(view.points[468 if view.angle>0 else 473,:2]).astype(int)
    h,w = output.lens.shape
    if not (3<=px<w-3 and 3<=py<h-3 and output.lens[py-3:py+4,px-3:px+4].min()>.45):
        return False
    ratio = metrics["normalized_width_px"]/(measurement["scale"]*measurement["width_mm"])
    return .80 <= ratio <= 1.25


def _project(vision, ref, q, asset, measurement, front, prepared, panel, accent, *, supplied=False):
    profile = not supplied or abs(q.angle) > 40
    out = render(q,asset,measurement,front,prepared=prepared,
                 inspect_temple=True,panel=panel,profile=profile,accent=accent,
                 photographic=measurement.get("photographic",False))
    metrics,issues = inspect(vision,ref,q,out,measurement)
    # The ordinary verifier expects both pupils. Only the non-actionable
    # profile may use the near pupil plus front-referenced product width.
    if any(not profile or e!="Frame fit could not be verified." for e in issues):
        raise Reject("Couldn’t preserve the frame or likeness at this angle.")
    if profile and not _close_enough(q,out,measurement,metrics):
        raise Reject("The visible eye and lens did not line up.")
    return dict(yaw=round(q.angle,1), image=encode(out.image),
                source="supplied" if supplied else "generated",
                detail=encode(out.temple_detail) if out.temple_detail is not None else None,
                warning="")


def _prefer_alternative(first, other, target, *, adjusted=False):
    """Choose between complete model renders before fitting the real frame."""
    q, error, lids, drift = first
    candidate, new_error, new_lids, new_drift = other
    if abs(candidate.angle)<target-10 or new_error>error+.01:
        return False
    gain = candidate.identity-q.identity
    lid_gain = lids-new_lids if lids and new_lids else 0.
    if lid_gain < -.08:
        return False
    if adjusted:
        # Don't allow the correction to put the pupil in the other corner.
        if new_drift is None or new_drift < -.05 or new_drift > drift+.015:
            return False
        gaze_gain = drift-new_drift
        if gaze_gain >= .08 and lid_gain >= -.04 and gain >= -.032:
            return True
        if gaze_gain >= .025 and lid_gain >= .08 and gain >= -.02:
            return True
        if gaze_gain >= .02 and lid_gain >= .035 and gain >= .025:
            return True
    if lid_gain >= .08 and gain >= -.01:
        return True
    return gain>=.045 or (error-new_error>=.02 and gain>=0)


def _restore_expression(vision, ref, source, view):
    """Validate a local correction independently of the pose and frame fit."""
    error, deficit = expression_error(source, view)
    if error < .010 or not .007 <= abs(deficit) <= .04:
        return None
    # The fitting mesh predates display lighting. Confirm the direction of
    # the error on the exact pixels used for the before/after comparison.
    visible_source = replace(source, points=vision.landmarks(source.image))
    visible = replace(view, points=vision.landmarks(view.image))
    before, loss = expression_error(visible_source, visible)
    if before < .008 or abs(loss) < .006 or deficit * loss <= 0:
        return None
    # The smooth falloff moves the inner landmarks slightly less than the
    # corner itself. Compensate only when lip opening is already stable.
    shift = loss * (1.2 if before - abs(loss) < .002 else 1.)
    image = match_corner(visible, shift)
    if image is None:
        return None
    # Remeasure the displayed pixels. A second detection can jitter the eyes
    # even when unchanged. Keep the original fitting anchors for projection.
    points = vision.landmarks(image)
    if not np.isfinite(points).all() or abs(yaw(points) - view.angle) > 2:
        return None
    new_error, residual = expression_error(visible_source, replace(view, points=points))
    if (new_error <= 0 or new_error > before - .004
            or abs(residual) > abs(loss) - .002
            or new_error - abs(residual) > before - abs(loss) + .002):
        return None
    identity = float(ref @ vision.feature(image, points))
    if not math.isfinite(identity) or identity < max(.48, view.identity - .025):
        return None
    return replace(view, image=image, identity=identity)


def _check_profile(front, q, magnitude, target):
    if not 43 <= magnitude <= 76 or abs(magnitude-target)>13:
        raise Reject("The estimated angle is too far from the requested turn.")
    error = _shape_error(front,q)
    if error>.115:
        raise Reject("Could not preserve facial proportions at this angle.")
    return error


def _profile_candidates(vision, turn, light, ref, front, sign, target, initial=None, *,
                        single=True, attempts=None, identity=False):
    """Compare at most two poses, retaining a plain retry for weak likeness."""
    command = target
    gaze = 0.
    ease_turn = False
    compare_identity = False
    accepted = None
    failure = "Could not render this turn."
    for attempt in range(3):
        try:
            if attempts is not None and not gaze:
                attempts[command] = False
            if not attempt and initial is not None:
                image = initial
            elif gaze:
                image = turn(sign*command, gaze=gaze)
            else:
                image = turn(sign*command)
            q = _display(vision,image,ref,light,True)
            if attempts is not None and not gaze:
                attempts[command] = True
            magnitude = -sign*q.angle
            if not attempt and target==60 and 38 <= magnitude < 47:
                command = 65
                continue
            error = _check_profile(front,q,magnitude,target)
            lids = eye_error(front,q)
            drift = gaze_drift(front,q) if single else None
            measured = q,error,lids,drift
            if attempt:
                if accepted is None:
                    return [q]
                if compare_identity:
                    if prefer_identity(front,accepted,measured,target):
                        return [q,accepted[0]]
                    break
                if ease_turn:
                    previous = expression_error(front, accepted[0])[0]
                    current = expression_error(front, q)[0]
                    if not 0 < current <= previous + .004:
                        break
                if _prefer_alternative(accepted,measured,target,adjusted=bool(gaze)):
                    return [q,accepted[0]]
                if gaze and command!=target and not ease_turn:
                    gaze = 0.
                    continue
                break
            accepted = measured
            if target!=60 or magnitude<52:
                break
            plan = identity_retry(front, measured, target) if single and identity else None
            if plan is not None:
                command, gaze = plan
                compare_identity = True
                continue
            # Spend the existing retry on the same pose when the visible
            # iris crowds the nose. Low likeness still takes priority.
            if drift is not None and error<=.065 and q.identity<.54 and drift>.2:
                command, gaze = 57, .012
                continue
            if drift is not None and drift>.245 and q.identity>=.54 and error<=.065:
                gaze = .017 if drift>.36 else (.016 if lids>.2 else .012)
                # When the mouth and eyes both drift, use the same retry to
                # ease the rotation. Keep all the existing acceptance gates.
                if drift > .36 and expression_error(front, q)[0] > .010:
                    command = 57
                    ease_turn = True
                continue
            if q.identity>=.65 and error<=.065 and lids<=.2:
                break
            command = 57
        except (Reject,cv.error) as exc:
            if isinstance(exc,Reject):
                failure = str(exc)
            if gaze and command!=target and not ease_turn and not compare_identity:
                gaze = 0.
                continue
            if attempt or target!=60:
                break
            command = 55
    if accepted is None:
        raise Reject(failure)
    return [accepted[0]]


def _recover_profiles(vision, turn, alternate, light, ref, front, sign, target, attempts, *, projected):
    """At most two more poses for a missing side. Validate against the original selfie."""
    if projected:
        # The bare portrait passed. Ease the turn for the actual frame.
        plan = [(turn,c,{}) for c in (55,57) if c not in attempts]
    elif 65 in attempts:
        # The original crop underturned at the requested angle.
        plan = [(alternate,65,{}), (alternate,60,{})]
    elif attempts.get(60) is False and attempts.get(55) is False:
        # Neither portrait passed likeness. Give the encoder more face detail.
        plan = [(alternate,60,dict(scale=1.23)), (alternate,57,dict(scale=1.23,gaze=.012))]
    else:
        # The 55-degree fallback preserved likeness but missed the required yaw.
        plan = [(turn,57,{}), (alternate,60,dict(scale=.86))]
    reached_frame = False
    for render_turn,command,kwargs in plan:
        try:
            if reached_frame and kwargs.get("gaze"):
                # The closer crop recovered the bare face but the frame
                # obscured too much. Ease the angle without shifting gaze.
                kwargs = dict(scale=kwargs["scale"])
            image = render_turn(sign*command, **kwargs)
            q = _display(vision,image,ref,light,True)
            _check_profile(front,q,-sign*q.angle,target)
            if render_turn is alternate:
                from .profile_source import clean_context
                q = clean_context(vision,ref,q,raw=image)
            reached_frame = True
            yield q
        except (Reject,cv.error):
            continue


def _fit_reference(view):
    """Undo small head turns in the measured geometry only, never the photo."""
    if abs(view.angle) <= 6:
        return view
    points = view.points.copy()
    center = points[[468,473]].mean(axis=0)
    a = math.radians(view.angle)
    c, s = math.cos(a), math.sin(a)
    points[:,[0,2]] = (points[:,[0,2]]-center[[0,2]]) @ np.array([[c,-s],[s,c]]) + center[[0,2]]
    return replace(view,points=points,angle=0.)


def preview(engine, blob, pid, target, sides, *, complete=False):
    parallel = (engine.economy or getattr(engine,"profile_quality",False) is True) and engine.vision.studio.device == "cuda"
    slots = 2 if sides is not None else 1
    with ThreadPoolExecutor(max_workers=slots) if parallel else nullcontext() as worker:
        return _views(engine, blob, pid, target, sides, complete, worker)


def _supplied_sources(vision, sides, ref, worker):
    """Check both supplied views before posing either. Preserve slot order."""
    def check(camera, slot, sign, workers=None):
        try:
            source, _, _, light, masks = camera.prepare(
                read_photo(sides[slot]), turned=True, return_masks=True, workers=workers,
                profile_input=True)
            photo = camera.portrait(source, ref, front_masks=masks)
        except Reject as exc:
            raise Reject(f"Retake the {slot} photo. {exc}", exc.code, slot) from exc
        except cv.error as exc:
            raise Reject(f"Retake the {slot} photo in even light.", "invalid_photo", slot) from exc
        if not 12 <= -sign*photo.angle <= 68:
            raise Reject(f"For the {slot} photo, turn to your {slot} and keep your whole face in view.",
                         "wrong_side", slot)
        if not math.isfinite(photo.identity) or photo.identity < .48:
            raise Reject(f"Check the {slot} photo matches the front in similar lighting.", "identity", slot)
        return source, light, photo, masks

    if worker is None:
        return [check(vision, "right", 1), check(vision, "left", -1)]
    # The background job must never wait for another job on this pool.
    left = worker.submit(check, vision.side_camera(), "left", -1)
    try:
        return [check(vision, "right", 1, worker), left.result()]
    finally:
        wait([left])


def _views(engine, blob, pid, target, sides, complete, worker):
    start = time.perf_counter()
    vision = engine.vision
    studio = vision.studio
    quality = getattr(engine,"profile_quality",False) is True and target == 60

    def prepare_product():
        frame = engine.frames[pid]
        # A profile preview must respect an open product incident. Only a
        # verified standard set may close it via ProductMemory.finish.
        memory = getattr(engine, "product_memory", None)
        try:
            if memory is not None and memory.route(pid)["route"] == "fresh":
                asset, _ = engine.product(frame, fresh=True)
            else:
                asset, _ = engine.product(frame)
        except OSError as exc:
            raise Reject("Frame photos unavailable. Choose another frame or retry.",
                         "frame_unavailable", None) from exc
        prepared = rim_source(asset[0], asset[1])
        panel, accent = side_layers(frame, asset[3])
        return frame, asset, prepared, panel, accent

    # One selfie already overlaps product work with the GPU batch. With
    # three uploads we can instead overlap it with front input analysis.
    image = read_photo(blob)
    product = worker.submit(prepare_product) if worker and sides is not None else None
    base, points, ref, info, masks = vision.prepare(
        image, allow_turn=sides is None, return_masks=True,
        workers=worker, turn_degrees=None)
    del image
    input_angle = yaw(points)
    if not math.isfinite(input_angle) or abs(input_angle)>15:
        raise Reject("For side profiles, face the camera with both eyes visible. "
                     "Keep your head within 15° of straight ahead.", "align_front")

    def prepare_front():
        photo = _display(vision,base,ref,info,False,masks=masks)
        if (complete or sides is not None) and abs(photo.angle) > 9:
            raise Reject("Face the camera for the front view.", "align_front")
        front = _fit_reference(photo)
        frame, asset, prepared, panel, accent = product.result() if product else prepare_product()
        measurement = fit(front,frame)
        seat = bridge_fit(front,asset[1],measurement)
        if seat:
            measurement["bridge_fit"] = seat
        straight = None
        if quality:
            measurement["photographic"] = True
        if complete:
            display = front_finish(vision,ref,photo) if quality else photo
            try:
                straight = _project(vision,ref,display,asset,measurement,front,prepared,
                                    panel,accent,supplied=True)
            except (Reject,cv.error):
                if display is photo:
                    raise
                straight = _project(vision,ref,photo,asset,measurement,front,prepared,
                                    panel,accent,supplied=True)
        return front, asset, measurement, prepared, panel, accent, straight

    # Overlap CPU-only front verification and catalogue work with the single
    # batched pair. Join before lending either CPU model to a side.
    pending = worker.submit(prepare_front) if worker and sides is None else None
    shared = pair = None
    if pending:
        shared = studio.prepare_profile(base, masks=masks)
        pair = shared([target,-target])
    front,asset,measurement,prepared,panel,accent,straight = (
        pending.result() if pending else prepare_front())
    directions = (("right",1),("left",-1))
    if sides is not None:
        if set(sides)!={"right","left"} or len({blob,*sides.values()})!=3:
            raise Reject("Choose three distinct photos.")
        sources = _supplied_sources(vision, sides, ref, worker)
    else:
        sources = [(base,info,front,masks)]*2

    if sides is None and shared is None:
        shared = studio.prepare_profile(base, masks=masks)
        pair = shared([target,-target]) if studio.device=="cuda" else None
    recover = sides is None and target == 60 and getattr(engine,"recover_profiles",False) is True
    if recover and not hasattr(shared,"alternate"):
        from .profile_source import attach_alternate
        attach_alternate(studio, base, shared, pair)
    gpu = Lock()
    readers = vision.profile_readers() if worker else (vision, vision)

    def side(i):
        vision = readers[i]
        sign = directions[i][1]
        source,light,expression_ref,source_masks = sources[i]
        render_turn = shared

        def turn(command, **kwargs):
            # One GPU, two independent CPU readers. Serialize only the model
            # forwards, so verification can overlap the other side's retry.
            nonlocal render_turn
            with gpu:
                if render_turn is None:
                    render_turn = studio.prepare_profile(source, masks=source_masks)
                return render_turn(command, **kwargs)

        def alternate(command, *, gaze=0., scale=.91):
            with gpu:
                return shared.alternate(command, gaze=gaze, scale=scale)

        best = None
        message = "Could not render this turn."
        attempts = {} if recover else None
        # A real profile near the requested yaw needs no synthesized face.
        # Use the checked source, retaining the front as the identity anchor.
        prefer_supplied = sides is not None and abs(expression_ref.angle) >= target-5
        if prefer_supplied:
            try:
                original = _display(vision,source,ref,light,False,masks=source_masks)
                directly = _project(vision,ref,original,asset,measurement,front,
                                    prepared,panel,accent,supplied=True)
                return dict(directly, fallback=False)
            except (Reject,cv.error):
                pass
        try:
            candidates = _profile_candidates(
                vision,turn,light,ref,front,sign,target,
                initial=pair[i] if pair is not None else None, single=sides is None,
                attempts=attempts, identity=quality)
        except (Reject,cv.error) as exc:
            candidates = []
            if isinstance(exc,Reject):
                message = str(exc)
        if candidates:
            try:
                corrected = _restore_expression(vision,ref,expression_ref,candidates[0])
                if corrected is not None:
                    candidates.insert(0,corrected)
            except (Reject,cv.error):
                # A failed optional correction must never drop a verified view.
                pass
            try:
                refined = refine_profile(vision, ref, expression_ref, candidates[0],
                                         single=sides is None)
                if refined is not None:
                    candidates.insert(0,refined)
            except (Reject,cv.error):
                pass
        # Recovery is lazy. No extra renders for a verified side, even when
        # the other side is missing.
        retries = (_recover_profiles(vision,turn,alternate,light,ref,front,sign,target,attempts,
                                     projected=bool(candidates)) if recover else ())
        for q in chain(candidates,retries):
            if quality:
                try:
                    detailed = side_finish(vision,ref,front,q,reference=expression_ref)
                    if detailed is not None:
                        best = _project(vision,ref,detailed,asset,measurement,front,prepared,panel,accent)
                        break
                except (Reject,cv.error):
                    # A texture change must never cost an otherwise valid side.
                    pass
            try:
                best = _project(vision,ref,q,asset,measurement,front,prepared,panel,accent)
                break
            except (Reject,cv.error) as exc:
                if isinstance(exc,Reject):
                    message = str(exc)
        # An authentic angle is preferable to an unstable extrapolation.
        # Recheck the supplied side and never relabel it as a deeper turn.
        if sides is not None and best is None:
            try:
                original = _display(vision,source,ref,light,False,masks=source_masks)
                best = _project(vision,ref,original,asset,measurement,front,
                                prepared,panel,accent,supplied=True)
            except (Reject,cv.error):
                pass
        if best is None:
            return dict(image=None,detail=None,yaw=None,warning=message)
        # Fallback tracks a change of photo source, independently of measured
        # angle and internal refinements of the same generated portrait.
        if sides is not None:
            best = dict(best, fallback=(best["source"] == "supplied") != prefer_supplied)
        return best

    other = worker.submit(side,1) if worker else None
    views = [side(0), other.result() if other else side(1)]
    if not any(item["image"] for item in views):
        raise Reject(views[0]["warning"]+" Try a smaller turn.")
    elapsed = time.perf_counter()-start
    cost = price(elapsed,engine.hourly)
    report = dict(pid=pid,target=target,mode="three" if sides is not None else "single",
                  views=views,seconds=round(elapsed,5),paise=round(cost,5),
                  loaded_paise=round(cost/.60,5))
    if complete:
        report["front"] = straight
        report["complete"] = all(item["image"] for item in views)
        report["review_required"] = any(
            light.get("isolated_foreground") or light.get("frame_recovery")
            for light in (info, *(entry[1] for entry in sources)))
    return report
