"""Independent likeness diagnostics on displayed, unframed portrait pixels."""
import cv2 as cv
import numpy as np

from tryon import expression, jaw, profile_likeness as eyes
from tryon.face import Portrait, Reject, yaw


def _visible(vision, source):
    try:
        points = vision.landmarks(source.image)
    except (Reject, cv.error):
        return None
    if (points is None or points.ndim != 2 or points.shape[1] != 3
            or len(points) < 468 or not np.isfinite(points).all()):
        return None
    return Portrait(source.image, points, yaw(points), None)


def measure(vision, ref, front, view, *, identity_if=None):
    """Return signed yaw and gaze, identity similarity and unsigned errors.

    Eye includes iris and brow detail. Lid only measures the lid contours.
    Missing evidence is never counted as a perfect match.
    An optional geometry predicate can skip recognition for rejected edits.
    """
    front = _visible(vision, front)
    view = _visible(vision, view)
    scores = _geometry(front, view)
    if (ref is not None and view is not None and len(view.points) > 473
            and (identity_if is None or identity_if(scores))):
        try:
            similarity = float(ref @ vision.feature(view.image, view.points))
            if np.isfinite(similarity):
                scores["identity"] = similarity
        except (Reject, cv.error):
            pass
    return scores


def _geometry(front, view):
    scores = dict.fromkeys(("identity", "jaw", "eye", "lid", "gaze", "shape", "expression", "yaw"))
    if view is None:
        return scores
    scores["yaw"] = float(view.angle)
    if front is None or view.angle == 0:
        return scores

    # Ranking helpers also return zero for unsupported measurements.
    right = view.angle > 0
    contour = jaw._RIGHT if right else jaw._LEFT
    mouth = expression._RIGHT if right else expression._LEFT
    pair = (front.points, view.points)
    if all(jaw._profile(p, contour) is not None for p in pair):
        scores["jaw"] = jaw.jaw_error(front, view)
    if all(expression._mouth(p, mouth) is not None for p in pair):
        scores["expression"] = expression.expression_error(front, view)[0]
    scores["eye"] = eyes.eye_detail_error(front, view)
    if all(len(p) > (468 if right else 473) for p in pair):
        scores["gaze"] = eyes.gaze_drift(front, view)
    try:
        scores["shape"] = eyes.shape_error(front, view)
        _, upper, lower = eyes._RIGHT if right else eyes._LEFT
        y = front.points[:, 1]
        if np.median(y[lower] - y[upper]) >= .01 * (y[152] - y[10]):
            scores["lid"] = eyes.eye_error(front, view)
    except Reject:
        pass
    return {k: float(v) if v is not None and np.isfinite(v) else None for k, v in scores.items()}


def texture(vision, view):
    """Fine-scale luminance contrast (%) on bare, displayed portrait pixels.

    Compare matched poses. Higher contrast can also reflect noise or sharpening,
    and does not establish recovered subject detail or identity.
    """
    scores = dict.fromkeys(("eye_detail", "jaw_detail", "skin_detail"))
    visible = _visible(vision, view)
    if visible is None:
        return scores
    p = visible.points[:, :2]
    height = float(np.linalg.norm(p[152] - p[10]))
    if not 128 <= height <= max(view.image.shape[:2]):
        return scores

    # Scale the passband with face height without resampling the image.
    gray = cv.cvtColor(view.image, cv.COLOR_BGR2GRAY).astype(np.float32)
    scale = height / 300
    radius = int(np.ceil(3 * 1.6 * scale))
    kernel = (2 * radius + 1,) * 2
    base = cv.GaussianBlur(gray, kernel, 1.6 * scale)
    band = cv.GaussianBlur(gray, kernel, .65 * scale) - base
    contrast = 100 * band / np.maximum(base, 32)

    # Keep the entire filter footprint off hair, background and crop edges.
    valid = np.ones(gray.shape, np.uint8)
    if view.skin is not None:
        valid &= view.skin >= .6
    if view.hair is not None:
        valid &= view.hair < .25
    valid = cv.erode(valid, np.ones(kernel, np.uint8), borderType=cv.BORDER_CONSTANT,
                     borderValue=0).astype(bool)
    y, x = np.ogrid[:gray.shape[0], :gray.shape[1]]
    sides = [((33, 133), 172, 61, 205), ((263, 362), 397, 291, 425)]
    if abs(visible.angle) > 10:
        sides = [sides[0 if visible.angle > 0 else 1]]
    patches = {key: [] for key in scores}
    for corners, angle, lip, cheek in sides:
        # Move inward from the jaw outline to avoid measuring silhouette contrast.
        regions = (
            ("eye_detail", p[list(corners)].mean(axis=0), .085),
            ("jaw_detail", .65 * p[angle] + .35 * p[lip], .055),
            ("skin_detail", p[cheek], .055),
        )
        for key, (cx, cy), fraction in regions:
            r = fraction * height
            inside = valid & ((x - cx)**2 + (y - cy)**2 <= r*r)
            if inside.sum() >= .5 * np.pi * r*r:
                patches[key].append(float(np.sqrt(np.mean(contrast[inside]**2))))
    for key, values in patches.items():
        if values:
            scores[key] = float(np.mean(values))
    return scores
