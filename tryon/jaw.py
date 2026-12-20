"""Compare the visible lower face across nearby candidate poses."""
import numpy as np


# Cheek to chin, in the same order on each side of the face.
_RIGHT = [132, 58, 172, 136, 150, 149, 176, 148]
_LEFT = [361, 288, 397, 365, 379, 378, 400, 377]
# Outer lip contour, including both peaks of the upper lip.
_LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
         375, 321, 405, 314, 17, 84, 181, 91, 146]


def _profile(points, side):
    if points is None or points.ndim != 2 or points.shape[1] != 3 or len(points) <= max(side):
        return None
    # Use 3-D distances throughout. The projected face width changes sharply
    # with yaw and the inferred far cheek may be almost completely hidden.
    landmarks = points[[10, 152, 2, 13, 14, 17] + side].astype(float)
    if not np.isfinite(landmarks).all():
        return None
    height = np.linalg.norm(landmarks[0] - landmarks[1])
    if height < 1:
        return None
    scaled = (landmarks - landmarks[1]) / height
    lower = np.linalg.norm(scaled[2:6], axis=1)
    if not (.18 < lower[0] < .60 and np.all((lower[1:] > .04) & (lower[1:] < .42))):
        return None

    # Measure the bow of the jaw about its own cheek-to-chin chord. Sliding
    # along the chord as the visible contour changes should cost little.
    chord, jaw = scaled[6], scaled[7:]
    span = np.linalg.norm(chord)
    if not .25 < span < 1.1:
        return None
    axis = chord / span
    along = jaw @ axis
    if not (span > along[0] > along[-1] > 0 and np.all(np.diff(along) < 0)):
        return None
    bow = np.linalg.norm(jaw - along[:, None] * axis, axis=1)
    if not .01 < np.median(bow) < .30:
        return None
    return bow, lower


def jaw_error(front, view):
    """Median contour and lower-face drift in face heights, equally weighted.

    Use only for ranking similar turns. Zero also means insufficient evidence.
    """
    if not np.isfinite(view.angle) or view.angle == 0:
        return 0.
    side = _RIGHT if view.angle > 0 else _LEFT
    source, result = _profile(front.points, side), _profile(view.points, side)
    if source is None or result is None:
        return 0.
    contour = np.median(np.abs(source[0] - result[0]))
    lower = np.median(np.abs(source[1] - result[1]))
    return float((contour + lower) * .5)


def jaw_shift(front, view) -> float | None:
    """Signed chin-to-lip deficit in face heights, corroborated by the jaw.

    A shortened chin should coincide with a more bowed near contour.
    """
    if not np.isfinite(view.angle) or view.angle == 0:
        return None
    side = _RIGHT if view.angle > 0 else _LEFT
    source, result = _profile(front.points, side), _profile(view.points, side)
    if source is None or result is None:
        return None
    # Skip the nose base. Take the median of paired changes at 13, 14, 17.
    shift = float(np.median(source[1][1:] - result[1][1:]))
    bow_change = np.median(result[0] - source[0])
    return shift if shift * bow_change > 0 else None


def mouth_lift(front, view, change):
    """Recover space below a low mouth only when it moved away from the nose."""
    if change is None or not .015 <= change <= .085:
        return 0

    def spacing(p):
        delta = p[[0, 13, 14, 17]] - p[2]
        height = np.linalg.norm(p[152] - p[10])
        return np.column_stack((delta[:, 1], np.linalg.norm(delta, axis=1))) / height

    p = view.points
    # Both the projected and 3-D measurements must agree. A short chin
    # alone does not imply the mouth is misplaced.
    excess = np.median(spacing(p) - spacing(front.points), axis=0).min()
    height = np.linalg.norm(p[152] - p[10])
    lips = p[_LIPS, :2]
    gap = lips[:, 1].min() - p[2, 1]
    if (not .01 <= excess <= .09 or not np.isfinite(lips).all()
            or gap < .06 * height or p[152, 1] - lips[:, 1].max() < .09 * height
            or not .05 * height <= np.ptp(lips[:, 0]) <= .45 * height):
        return 0
    # A whole-pixel translation keeps the shape and texture of the lips.
    return round(min(.6 * excess * height, .5 * change * height, .018 * height, .20 * gap))


def apply_mouth_lift(view, my, lift):
    """Translate the mouth as a unit. Taper to zero at nose, chin and cheeks."""
    p = view.points
    h = np.linalg.norm(p[152] - p[10])
    lips = p[_LIPS, :2]
    top = lips[:, 1].min() - lift
    bottom = lips[:, 1].max() - lift
    cx = p[13, 0]
    width = np.max(abs(lips[:, 0] - cx))
    y, x = np.ogrid[:my.shape[0], :my.shape[1]]
    y, x = y.astype(np.float32), x.astype(np.float32)

    def smooth(t):
        t = np.clip(t, 0, 1)
        return t*t*(3-2*t)

    fade = smooth((y-p[2,1]) / (top-p[2,1]))
    fade *= smooth((p[152,1]-y) / (p[152,1]-bottom))
    my += lift * fade * smooth((width + .17*h - abs(x-cx)) / (.17*h))


def adjust_jaw(front, view, mx, my, change, *, gentle=False):
    """Modify an identity inverse map in place after jaw_shift corroborates drift."""
    p = view.points
    side = _RIGHT if view.angle > 0 else _LEFT
    height = np.linalg.norm(p[152] - p[10])
    cx, cy = p[152, :2]
    # Limit the chin correction to a fraction of the lip-to-chin gap. Keep
    # the lower lip still, even when the person smiles or opens their mouth.
    gap = cy - p[17, 1]
    if gap <= .075 * height:
        return
    strength = .65 if gentle else 1.
    limit = min(.012 * height, .10 * gap)
    length = strength * np.clip(.5 * height * change, -limit, limit)
    y, x = np.ogrid[:my.shape[0], :my.shape[1]]
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    radius = ((x-cx)/(.32*height))**2 + ((y-cy-length)/(.33*height))**2
    fade = np.clip((y-p[17,1]) / gap, 0, 1)
    my -= length * np.maximum(1-radius, 0)**2 * fade**2 * (3-2*fade)

    # Correct the near mandibular angle independently of the chin. Project
    # the measured bow difference onto the normal of the visible jaw chord.
    source, result = _profile(front.points, side), _profile(p, side)
    if source is None or result is None:
        return
    bow = np.median(result[0][1:4] - source[0][1:4])
    if bow * change <= 0:
        return
    dx, dy = p[side[0], :2] - p[152, :2]
    span = np.hypot(dx, dy)
    if span < .35 * height:
        return
    nx, ny = np.sign(dx) * np.array([-dy, dx]) / span
    tx, ty = p[side[2], :2]
    # Stop before the mouth corners. A compact support also leaves the
    # ear, eyes and far cheek alone.
    corner = p[61 if view.angle > 0 else 291, 0]
    fade = np.clip((x-corner) * np.sign(dx) / (.16*height), 0, 1)
    radius = ((x-tx)/(.34*height))**2 + ((y-ty)/(.27*height))**2
    amount = strength * height * np.clip(.7 * bow, -.033, .033)
    weight = amount * np.maximum(1-radius, 0)**2 * fade
    mx += nx * weight
    my += ny * weight
