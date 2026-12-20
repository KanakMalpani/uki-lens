"""Compare a generated turn to the same side of the actual frontal mesh."""
import math

import numpy as np

from .face import Reject


# Both eyes run from temple to nose. Choose once using the measured yaw of
# the turn. The original photo's yaw and the motion command can differ in sign.
_RIGHT = ([33, 133], [161, 160, 159, 158, 157], [163, 144, 145, 153, 154])
_LEFT = ([263, 362], [388, 387, 386, 385, 384], [390, 373, 374, 380, 381])


def _height(y):
    height = y[152] - y[10]
    if not math.isfinite(height) or height < 1:
        raise Reject("Could not verify the face shape at this angle.")
    return height


def shape_error(front, view):
    """Maximum vertical feature drift as a fraction of face height."""
    corners = (_RIGHT if view.angle > 0 else _LEFT)[0]

    def proportions(points):
        y = points[:, 1]
        features = np.array([np.mean(y[corners]), y[2], (y[13]+y[14])*.5])
        return (features - y[10]) / _height(y)

    error = float(np.max(np.abs(proportions(front.points) - proportions(view.points))))
    if not math.isfinite(error):
        raise Reject("Could not verify the face shape at this angle.")
    return error


def eye_error(front, view):
    """Bounded ranking signal for retries. Zero also means insufficient evidence.

    Yaw shortens the projected eye width and shifts the apparent iris. Compare
    only vertical distances from the near eye's corners, scaled by face height.
    Count a change in aperture fully and a shift of both lids at half weight.
    """
    corners, upper, lower = _RIGHT if view.angle > 0 else _LEFT

    def lids(points):
        y = points[:, 1]
        centre = np.mean(y[corners])
        return np.array([centre - y[upper], y[lower] - centre]) / _height(y)

    reference = lids(front.points)
    turned = lids(view.points)
    opening = float(np.median(reference.sum(axis=0)))
    # A closed or unresolved source eye gives no stable relative scale.
    if opening < .01 or not np.isfinite(reference).all() or not np.isfinite(turned).all():
        return 0.
    delta = turned - reference
    # Median over five lid pairs limits the influence of a stray landmark.
    aperture = np.median(np.abs(delta.sum(axis=0)))
    contour = np.median(np.abs(delta).sum(axis=0))
    return min(1., float(aperture + contour) / (2 * opening))


def eye_detail_error(front, view):
    """Near-eye discrepancy in [0, 1], or None for an unresolved eye.

    Use the 3-D forehead-to-chin axis to remove roll, pitch and scale.
    Compare only vertical iris extent and placement. Horizontal parallax
    belongs to gaze_drift. Use this for ranking, never as a rejection gate.
    """
    if not math.isfinite(view.angle):
        return None
    if view.angle > 0:
        (corners, upper, lower), iris, brow = _RIGHT, [470, 472], [70, 63, 105, 66, 107]
    else:
        (corners, upper, lower), iris, brow = _LEFT, [475, 477], [300, 293, 334, 296, 336]

    def detail(p):
        if len(p) <= iris[-1]:
            return None
        axis = p[152] - p[10]
        scale = float(axis @ axis)
        outer, inner = p[corners]
        if not math.isfinite(scale) or scale < 1 or np.linalg.norm((inner-outer)[:2]) < 16:
            return None
        heights = (p[upper + lower + iris + brow] - (inner + outer) * .5) @ axis / scale
        if not np.isfinite(heights).all():
            return None
        lids = heights[:10].reshape(2, 5)
        opening = np.median(lids[1] - lids[0])
        midline = np.median(lids.mean(axis=0))
        edges, arch = heights[10:12] - midline, midline - heights[12:]
        if not (.01 <= opening <= .12 and .02 <= edges[1] - edges[0] <= .14
                and abs(edges.mean()) <= opening and .03 <= np.median(arch) <= .3):
            return None
        return lids, edges, arch, opening

    source, result = detail(front.points), detail(view.points)
    if source is None or result is None:
        return None
    lids, edges, arch, opening = source
    new_lids, new_edges, new_arch, _ = result
    contour = np.median(np.abs(new_lids - lids).sum(axis=0)) / opening
    placement = np.mean(np.abs(new_edges - edges)) / opening
    brow_shift = np.median(np.abs(new_arch - arch)) / np.median(arch)
    return min(1., float(.5 * contour + .3 * placement + .2 * brow_shift))


def gaze_drift(front, view):
    """Excess displacement towards the nose, in visible eye widths.

    Ignore intentional off-axis gaze, closed eyes and ambiguous corners.
    Some displacement is expected when viewing an eyeball in profile.
    """
    corners, upper, lower = _RIGHT if view.angle > 0 else _LEFT
    iris = 468 if view.angle > 0 else 473

    def position(p):
        outer, inner = p[corners, :2]
        axis = inner - outer
        span = float(axis @ axis)
        if span < 16**2 or np.median(p[lower,1] - p[upper,1]) < 5:
            return None
        return float((p[iris,:2]-outer) @ axis) / span

    start, end = position(front.points), position(view.points)
    if (start is None or end is None or not .35 <= start <= .65
            or not .2 <= end <= .97):
        return None
    return end - start
