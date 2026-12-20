"""Optional, CPU-only contrast recovery on an unframed generated portrait."""
from dataclasses import replace

import cv2 as cv
import numpy as np


def _patch(portrait, centre, scale, radii, strength):
    """Measure detail on a matching landmark patch, without registering pixels."""
    h, w = portrait.image.shape[:2]
    x, y = np.rint(centre).astype(int)
    rx, ry = np.rint(scale * np.asarray(radii)).astype(int)
    if x-rx < 0 or y-ry < 0 or x+rx >= w or y+ry >= h:
        return None
    crop = np.s_[y-ry:y+ry+1, x-rx:x+rx+1]
    yy, xx = np.ogrid[-ry:ry+1, -rx:rx+1]
    weight = np.clip((1 - (xx/rx)**2 - (yy/ry)**2)*2, 0, 1).astype(np.float32)
    # Leave a margin between corrected pixels and hair or the silhouette.
    skin, hair = portrait.skin[crop], portrait.hair[crop]
    valid = ((skin >= .6) & (hair < .2)).astype(np.float32)
    valid = cv.erode(valid, np.ones((5, 5), np.uint8))
    weight *= cv.GaussianBlur(valid, (0, 0), 1.5) * valid
    if weight.sum() < .8 * rx * ry:
        return None
    gray = cv.cvtColor(portrait.image[crop], cv.COLOR_BGR2GRAY).astype(np.float32)
    # The stronger setting also restores a wider range of spatial frequencies.
    mid = cv.GaussianBlur(gray, (0, 0), (.35 + .30 * strength) * scale)
    base = cv.GaussianBlur(gray, (0, 0), (.75 + .90 * strength) * scale)
    band = mid - base
    contrast = np.sqrt(np.average(np.minimum((band / np.maximum(base, 40))**2, .32**2),
                                  weights=weight))
    return contrast, crop, weight, band, gray-mid, gray


def enhance(reader, ref, front, view, *, strength=.5):
    """Use the selfie as a contrast ceiling. Keep the original pose and fit."""
    if not 0 <= strength <= 1:
        raise ValueError("Expected strength between 0 and 1")
    if not strength or not 30 <= abs(view.angle) <= 75 or not abs(front.angle) <= 15:
        return view
    patches = []
    right = view.angle > 0
    corners, jaw, lip = (([33, 133], 172, 61) if right else ([263, 362], 397, 291))
    for portrait in (front, view):
        p = portrait.points[:, :2]
        if (portrait.skin is None or portrait.hair is None or len(p) < 468
                or not np.isfinite(p).all()):
            return view
        scale = float(np.linalg.norm(p[152] - p[10])) / 300
        if not .5 <= scale <= 2:
            return view
        eye = p[corners].mean(axis=0) + .045 * (p[10] - p[152])
        beard = .65 * p[jaw] + .35 * p[lip]
        patches.append((_patch(portrait, eye, scale, (58, 47), strength),
                        _patch(portrait, beard, scale, (49, 39), strength)))

    result = None
    for source, target in zip(*patches):
        if source is None or target is None:
            continue
        contrast, crop, weight, band, fine, gray = target
        if contrast < .005 or source[0] <= 1.08 * contrast:
            continue
        gain = min(strength, source[0] / contrast - 1)
        # Retain only fine detail supported by the wider band. Do not transfer
        # iris pixels across a change in gaze or amplify isolated sensor noise.
        supported = np.clip(fine * np.sign(band), 0, np.abs(band))
        change = gain * (band + .6 * np.sign(band) * supported)
        # Suppress uncorrelated high-frequency noise on smooth skin.
        # Use a fixed pixel scale for sensor noise independent of face size.
        smooth = cv.GaussianBlur(gray, (0, 0), .75)
        structure = smooth - cv.GaussianBlur(smooth, (0, 0), 1.55)
        energy = cv.boxFilter(structure**2, -1, (9, 9))
        noise = cv.boxFilter((gray-smooth)**2, -1, (9, 9))
        confidence = np.clip((energy - .25 * noise) / (energy + .5), 0, 1)
        change = np.clip(change * confidence, -12, 12)
        change -= cv.GaussianBlur(change, (0, 0), 4)
        pixels = view.image[crop]
        b, g, r = cv.split(pixels)
        lo = -cv.min(cv.min(b, g), r).astype(np.float32)
        hi = 255 - cv.max(cv.max(b, g), r)
        delta = np.clip(np.rint(weight * np.clip(change, -12, 12)), lo, hi)
        if not delta.any():
            continue
        if result is None:
            result = view.image.copy()
        result[crop] = pixels + delta[..., None]
    return replace(view, image=result) if result is not None else view
