"""Optional offline mouth correction on a selected single-photo turn."""
from dataclasses import replace

import cv2 as cv
import numpy as np

from tryon import expression
from tryon.face import Reject
from tryon.jaw import jaw_error
from tryon.profile_likeness import eye_detail_error, eye_error, gaze_drift, shape_error
from .weight_metrics import _visible


def _warp(view, gap, lift):
    """Resample only existing lip pixels. Keep the two lips in vertical order."""
    p = view.points
    height = float(np.linalg.norm(p[152] - p[10]))
    cx, cy = p[[13, 14], :2].mean(axis=0)
    ex, ey = p[61 if view.angle > 0 else 291, :2]
    width = (cx - ex) * np.sign(view.angle)
    if (height < 100 or not .05*height <= width <= .26*height
            or abs(p[152, 0] - p[10, 0]) > .4*height):
        return None

    # Local coordinates along the visible lip seam. Leave the far corner,
    # nose, chin and frame anchors untouched.
    x0, x1 = int(min(cx, ex) - width), int(max(cx, ex) + width) + 1
    y0, y1 = int(min(cy, ey) - .12*height), int(max(cy, ey) + .12*height) + 1
    h, w = view.image.shape[:2]
    if x0 < 0 or x1 > w or y0 < 0 or y1 > h:
        return None
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    u = (x - cx) / (ex - cx)
    d = y - (cy + (ey - cy) * np.clip(u, 0, 1))
    falloff = np.maximum(1 - (d / (.115*height))**2, 0)**2
    centre = np.maximum(1 - ((u - .33) / .65)**2, 0)**2
    corner = np.maximum(1 - ((u - 1) / .95)**2, 0)**2
    spread = .5 * np.clip(gap, -.016, .026) * height
    transition = max(1.5, 1.25 * abs(spread), .5 * (p[14, 1] - p[13, 1]))
    # The lower lip moves farther than the upper lip. Limit stretching
    # near the teeth and reject any fold in the inverse map.
    shift = spread * (np.tanh(d / transition) + .1)
    my = y + falloff * (height * lift * corner - shift * centre)
    if np.min(np.diff(my, axis=0)) < .15:
        return None
    roi = np.s_[y0:y1, x0:x1]
    if view.hair is not None and np.any((view.hair[roi] > .5) & (abs(my - y) > .25)):
        return None
    image = view.image.copy()
    image[roi] = cv.remap(view.image, x, my, cv.INTER_CUBIC)
    return image


def _errors(front, view):
    side = expression._RIGHT if view.angle > 0 else expression._LEFT
    a, b = (expression._mouth(q.points, side) for q in (front, view))
    if a is None or b is None:
        raise Reject()
    return np.subtract(a, b), b[0]


def _quality(front, view):
    eye = eye_detail_error(front, view)
    gaze = gaze_drift(front, view)
    jaw = jaw_error(front, view)
    if eye is None or gaze is None or not jaw:
        raise Reject()
    return np.array([eye, eye_error(front, view), abs(gaze), jaw, shape_error(front, view)])


def improve(reader, ref, front, view):
    """Return the same object on weak evidence. Never replace fitting anchors."""
    if ref is None or view.identity is None or not 50 <= abs(view.angle) <= 68:
        return view
    try:
        source, before = (_visible(reader, q) for q in (front, view))
        if (source is None or before is None or abs(source.angle) > 15
                or abs(before.angle - view.angle) > 2 or len(before.points) < 478
                or len(source.points) < 478):
            return view
        drift, opening = _errors(source, before)
        gap, lift = drift
        # An unresolved seam cannot supply the missing mouth interior.
        if abs(gap) < .008 or (gap > 0 and (opening < .008 or
                before.points[14, 1] - before.points[13, 1] < 2)):
            gap = 0.
        if abs(gap) + abs(lift) < .008 or max(abs(drift)) > .045:
            return view
        image = _warp(replace(before, hair=view.hair), gap, np.clip(lift, -.016, .016))
        if image is None:
            return view
        after = _visible(reader, replace(view, image=image))
        if (after is None or len(after.points) < 478 or abs(after.angle - view.angle) > 2
                or abs(after.angle - before.angle) > 1.5):
            return view
        residual, _ = _errors(source, after)
        if (abs(residual).sum() > abs(drift).sum() - .004
                or np.any(abs(residual) > abs(drift) + .0015)
                or not np.all(_quality(source, after) <= _quality(source, before))):
            return view
        original = float(ref @ reader.feature(view.image, before.points))
        score = float(ref @ reader.feature(image, after.points))
        if not (np.isfinite([score, original, view.identity]).all()
                and score >= max(.48, original, view.identity)):
            return view
        return replace(view, image=image, identity=score)
    except (Reject, cv.error):
        return view
