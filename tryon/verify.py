"""Independent acceptance checks and permission gates for the local demo."""
import math

import cv2 as cv
import numpy as np

from .catalog import SIZE_BANDS
from .face import Reject, distance


def allow_selection(ids, frames):
    if not 1 <= len(ids) <= 10 or len(set(ids)) != len(ids):
        raise Reject("Choose between one and ten different frames.")
    if any(pid not in frames for pid in ids):
        raise Reject("Unknown frame. Select an item from this catalogue.")


def review_reason(face, result):
    """Only uncertain but verified results can enter the exception path."""
    if not result["passed"]:
        return None
    reasons = []
    if face.get("isolated_foreground") or any(
            side.get("isolated_foreground") for side in face.get("sides",{}).values()):
        reasons.append("Other faces were detected. Confirm the right person is shown in all three views.")
    if face.get("frame_recovery"):
        reasons.append("Your original glasses were removed. Check the eyes, nose and the new frame before adding it.")
    if face.get("intermediate_pose") or face.get("front_source") == "generated":
        reasons.append("The front view was reconstructed from a turned photo. Check your likeness and frame position.")
    return " ".join(reasons) or None


def allow_action(action, pid, session, consent=False):
    row = next((r for r in session["results"] if r["pid"] == pid), None)
    if not row or not row["passed"]:
        raise Reject("This frame has no accepted result in this session.")
    if action == "download" and consent is True:
        return True
    if action == "review" and consent is True and row.get("review") and not row.get("approved"):
        return True
    if action == "cart":
        if row.get("review") and not row.get("approved"):
            raise Reject("Review all three portraits before adding this frame.")
        return True
    if action == "size" and row["fit"]["source"] == "catalog" and row["fit"]["band"] in SIZE_BANDS:
        return True
    raise Reject("Action unavailable. Downloads require consent and sizes require catalogue evidence.")


def check_portraits(views):
    front, right, left = views
    if any(v.identity is None or not math.isfinite(v.identity) or v.identity < .48 for v in views):
        raise Reject("Could not preserve facial features. Try a straight-on photo in even light.")
    if not (abs(front.angle) <= 9 and -40 <= right.angle <= -10 and 10 <= left.angle <= 40):
        raise Reject("Could not verify two distinct turns. Look straight at the camera.")
    for slot,v in zip(("front","right","left"),views):
        if not np.isfinite(v.points).all() or distance(v.points,468,473) < 55:
            raise Reject("Move closer and keep both eyes visible.", "too_far", slot)
        if np.sign(v.angle)*(v.points[1,0] - v.points[[234,454],0].mean()) < 0 and abs(v.angle)>10:
            raise Reject("The nose and cheek landmarks disagree on the turn.", "pose", slot)


def inspect(vision, ref, view, render, fit):
    # Re-embed final pixels using the same aligned landmarks. Sunglasses can
    # lower this score. The pre-frame comparison is retained independently.
    post = float(ref @ vision.feature(render.image,view.points))
    solid = render.rim > .95
    if solid.sum() < 80:
        raise Reject("The rim is too faint to verify.")
    delta = cv.absdiff(render.image,render.texture)
    matches = float(cv.inRange(delta,(0,0,0),(12,12,12))[solid].mean()/255)
    diff = cv.absdiff(render.image,view.image)
    changes = cv.max(cv.max(diff[:,:,0],diff[:,:,1]),diff[:,:,2])
    outside = int(np.count_nonzero((changes>0) & ~render.support))
    evidence = float((changes[solid]>5).mean())
    x,y = np.rint(view.points[[468,473],:2]).astype(int).T
    in_bounds = ((x>=0)&(x<render.lens.shape[1])&(y>=0)&(y<render.lens.shape[0]))
    covers = bool(in_bounds.all() and np.all(render.lens[y,x]>.45))
    span = np.ptp(np.where(solid)[1])+1
    ratio = span / distance(view.points,234,454)
    # These two measurements are diagnostics. The nose landmark is a
    # proxy for seating and pose correction assumes a planar rim.
    offset = None
    if covers and x[1]>x[0]:
        line = int(round(float(view.points[[468,473],1].mean())))
        gap = np.flatnonzero(render.lens[line,x[0]:x[1]]<.25)
        if len(gap):
            offset = round(abs(float(x[0]+(gap[0]+gap[-1])/2-view.points[6,0])),3)
    cols = np.flatnonzero((render.rim>.5).any(axis=0))
    normalized = float(cols[-1]-cols[0]+1)/max(.5,math.cos(math.radians(view.angle)))
    metrics = dict(yaw=round(view.angle,1), portrait_cosine=round(view.identity,4),
                   normalized_width_px=round(normalized,3),bridge_offset_px=offset,
                   final_cosine=round(post,4), rim_color_match=round(matches,4),
                   rim_visible=round(evidence,4), outside_changes=outside, pupils_inside=covers,
                   width_ratio=round(float(ratio),3), arm_px=render.arm_px,
                   hinge_overlap_px=render.hinge_overlap_px,
                   ear_contact=render.ear_contact, ear_gap_px=render.ear_gap_px,
                   rim_connected=round(render.rim_connected,4),tinted=render.tint)
    errors = []
    if not math.isfinite(post) or post < .363:
        errors.append("Identity uncertain with this frame.")
    if not covers or abs(ratio-fit["ratio"])>.12:
        errors.append("Frame fit could not be verified.")
    if outside or matches < .97 or evidence < .60:
        errors.append("Unexpected changes around the rim.")
    if abs(view.angle)>=10 and (render.arm_px < 12 or render.hinge_overlap_px < 1):
        errors.append("Side arm did not connect to the rim.")
    if abs(view.angle)>=10 and render.ear_contact=="ear" and (
            render.ear_gap_px is None or not math.isfinite(render.ear_gap_px) or render.ear_gap_px>3):
        errors.append("Side arm did not reach the detected ear.")
    if render.rim_connected < .85:
        errors.append("The frame outline appears disconnected.")
    return metrics, errors
