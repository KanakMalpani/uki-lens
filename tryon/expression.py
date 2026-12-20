"""Preserve the wearer's own expression in estimated side views."""

import cv2 as cv
import numpy as np


# Inner lip pairs from the centre towards the visible cheek, then the
# outer and inner commissure and its first lower neighbour.
_RIGHT = ([13, 82, 81], [14, 87, 178], [61, 78, 95])
_LEFT = ([13, 312, 311], [14, 317, 402], [291, 308, 324])


def _mouth(points, side):
    upper, lower, corner = side
    # A 3-D forehead-to-chin axis follows roll and pitch. Projecting onto
    # it avoids normalising by a mouth width foreshortened by yaw.
    axis = points[152] - points[10]
    scale = float(axis @ axis)
    if not np.isfinite(scale) or scale < 1:
        return None
    lips = points[upper + lower + corner]
    if not np.isfinite(lips).all():
        return None
    span = lips[6] - lips[0]
    if not .05**2 <= (span @ span) / scale <= .35**2:
        return None
    top, bottom, edge = ((lips - lips[0]) @ axis / scale).reshape(3, 3)
    gap = float(np.median(bottom - top))
    lift = float(np.median((bottom + top) * .5) - np.median(edge))
    if not -.01 <= gap <= .20 or abs(lift) > .15:
        return None
    return max(0., gap), lift


def expression_error(front, view):
    """Return absolute error and signed loss of corner lift in face heights.

    Compare the same side in both meshes, even for an asymmetric smile.
    Opening the mouth cannot cancel lost curvature. Ignore (0, 0) when
    ranking alternatives as it also indicates insufficient evidence.
    """
    if not np.isfinite(view.angle):
        return 0., 0.
    side = _RIGHT if view.angle > 0 else _LEFT
    source, result = _mouth(front.points, side), _mouth(view.points, side)
    if source is None or result is None:
        return 0., 0.
    deficit = source[1] - result[1]
    return abs(deficit) + abs(source[0] - result[0]), deficit


def match_corner(view, deficit):
    """Follow a small measured change in visible lip curvature.

    The displacement vanishes with zero slope at the edge of its support.
    Keep the centre seam, silhouette and the far side fixed. Both lips move
    together so a closed mouth stays closed. No generative pass or face prior.
    """
    p = view.points
    height = float(np.linalg.norm(p[152] - p[10]))
    cx, cy = p[61 if view.angle > 0 else 291, :2]
    centre = (p[13, 0] + p[14, 0]) * .5
    width = (centre - cx) * np.sign(view.angle)
    if not (.05 * height <= width <= .26 * height and height >= 100):
        return None
    if abs(p[152, 0] - p[10, 0]) > .40 * height:
        return None
    rx, ry = .95 * width, .135 * height
    dy = float(np.clip(deficit, -.021, .021)) * height
    h, w = view.image.shape[:2]
    x0, x1 = int(cx - rx), int(cx + rx) + 1
    y0, y1 = int(cy - dy - ry), int(cy - dy + ry) + 1
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    if view.hair is not None and view.hair[round(cy), round(cx)] > .5:
        return None
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    r2 = ((x - cx) / rx)**2 + ((y - cy + dy) / ry)**2
    weight = np.maximum(1 - r2, 0)**2
    result = view.image.copy()
    result[y0:y1, x0:x1] = cv.remap(view.image, x, y + dy * weight, cv.INTER_CUBIC)
    return result
