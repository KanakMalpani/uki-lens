"""Source-guided CPU detail recovery for bare portraits, before drawing eyewear."""
from dataclasses import replace

import cv2 as cv
import numpy as np


def _regions(portrait, positive):
    """Match anatomical regions, never pixel positions, across the two poses."""
    p = portrait.points[:, :2]
    axis = p[152] - p[10]
    scale = float(np.linalg.norm(axis)) / 300
    if not .5 <= scale <= 2:
        return
    eye, jaw, corner = (([33, 133], 172, 61) if positive else ([263, 362], 397, 291))
    lips = p[[61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91]]
    for centre, radii in (
        (p[eye].mean(axis=0) - .032 * axis, (54, 42)),
        (.65 * p[jaw] + .35 * p[corner], (61, 47)),
        (.55 * p[corner] + .45 * p[0] - .058 * axis, (51, 29)),
        (.45 * p[152] + .32 * p[17] + .23 * p[jaw], (58, 46)),
    ):
        yield _region(portrait, centre, scale, radii, lips)


def _region(portrait, centre, scale, radii, lips):
    x, y = np.rint(centre).astype(int)
    rx, ry = np.rint(np.asarray(radii) * scale).astype(int)
    h, w = portrait.image.shape[:2]
    if x < rx or y < ry or x + rx >= w or y + ry >= h:
        return None
    crop = np.s_[y-ry:y+ry+1, x-rx:x+rx+1]
    valid = ((portrait.skin[crop] >= .6) & (portrait.hair[crop] < .2)).astype(np.uint8)
    # Exclude the entire mouth, including teeth and the smile corners.
    lip = np.rint(lips - [x-rx, y-ry]).astype(np.int32)
    cv.fillConvexPoly(valid, cv.convexHull(lip), 0)
    pad = 2 * int(np.ceil(3 * scale)) + 1
    valid = cv.erode(valid, np.ones((pad, pad), np.uint8),
                     borderType=cv.BORDER_CONSTANT, borderValue=0)
    yy, xx = np.ogrid[-ry:ry+1, -rx:rx+1]
    weight = np.clip(2 * (1 - (xx/rx)**2 - (yy/ry)**2), 0, 1).astype(np.float32)
    weight *= valid * cv.GaussianBlur(valid.astype(np.float32), (0, 0), 2 * scale)
    if weight.sum() < .65 * rx * ry:
        return None
    gray = cv.cvtColor(portrait.image[crop], cv.COLOR_BGR2GRAY).astype(np.float32)
    fine, mid, coarse = (cv.GaussianBlur(gray, (0, 0), s * scale) for s in (.6, 1.25, 2.4))
    bands = fine - mid, mid - coarse
    contrast = np.array([np.sqrt(np.average(np.minimum((b / np.maximum(coarse, 40))**2, .09),
                                            weights=weight)) for b in bands])
    return crop, weight, contrast, bands, gray


def recover(front, view):
    """Restore supported luminance bands up to the selfie's local contrast."""
    if not 30 <= abs(view.angle) <= 75 or not abs(front.angle) <= 15:
        return view
    for portrait in (front, view):
        if (portrait.points.ndim != 2 or len(portrait.points) < 468
                or portrait.points.shape[1] < 2 or not np.isfinite(portrait.points).all()
                or any(m is None or m.shape != portrait.image.shape[:2]
                       for m in (portrait.hair, portrait.skin))):
            return view

    delta = None
    for source, target in zip(_regions(front, view.angle > 0), _regions(view, view.angle > 0)):
        if source is None or target is None:
            continue
        crop, weight, contrast, (fine, mid), gray = target
        gain = np.clip(source[2] / np.maximum(contrast, .003) - 1.06, 0, [.85, .45])
        if not gain.any():
            continue
        # A bright or dark pixel alone is poor evidence of texture. Require
        # structured detail at a larger scale and attenuate noisy neighborhoods.
        smooth = cv.GaussianBlur(gray, (0, 0), .75)
        energy = cv.blur((smooth - cv.GaussianBlur(smooth, (0, 0), 1.65))**2, (9, 9))
        noise = cv.blur((gray - smooth)**2, (9, 9))
        support = np.clip((energy - .4 * noise) / (energy + 1), 0, 1)
        change = support * (.75 * gain[0] * fine + .55 * gain[1] * mid)
        change -= cv.GaussianBlur(change, (0, 0), 3)
        change = np.rint(weight * np.clip(change, -8, 8)).astype(np.int16)
        if not change.any():
            continue
        # Overlapping regions share a single bounded correction.
        if delta is None:
            delta = np.zeros(view.image.shape[:2], np.int16)
        delta[crop] = np.where(abs(change) > abs(delta[crop]), change, delta[crop])
    if delta is None:
        return view
    # Equal integer steps in BGR keep chroma fixed even near saturation.
    image = view.image.copy()
    x, y, w, h = cv.boundingRect(delta.astype(np.uint8))
    pixels = image[y:y+h, x:x+w]
    b, g, r = cv.split(pixels)
    lo = -cv.min(cv.min(b, g), r).astype(np.int16)
    hi = 255 - cv.max(cv.max(b, g), r)
    pixels[:] = pixels + np.clip(delta[y:y+h, x:x+w], lo, hi)[..., None]
    return replace(view, image=image)
