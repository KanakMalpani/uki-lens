"""Recover existing shadow detail inside the visible eye openings."""
import cv2 as cv
import numpy as np


# Refined mesh iris centre and corresponding closed loop along the lids.
_EYES = (
    (468, [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]),
    (473, [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]),
)


def enhance_eyes(image, points, info):
    """Apply a bounded, hue-preserving lift after display exposure, before frames."""
    if points is None or points.ndim != 2 or len(points) < 474 or points.shape[1] < 2:
        return image
    # Avoid amplifying any residual artefacts from eyewear removal.
    if info.get("frame_recovery"):
        return image

    height, width = image.shape[:2]
    out = image
    for iris, ids in _EYES:
        lids = points[ids, :2]
        centre = points[iris, :2]
        if not (np.isfinite(lids).all() and np.isfinite(centre).all()):
            continue
        if (lids < 2).any() or (lids >= (width-2, height-2)).any():
            continue
        contour = np.rint(lids).astype(np.int32)
        x, y, w, h = cv.boundingRect(contour)
        if not (16 <= w <= width*.25 and max(6, .12*w) <= h <= .6*w):
            continue
        if cv.pointPolygonTest(contour, tuple(map(float, centre)), False) <= 0:
            continue

        # Include one exterior pixel on every side for the distance transform.
        roi = np.s_[y-1:y+h+1, x-1:x+w+1]
        mask = np.zeros((h+2, w+2), np.uint8)
        cv.fillPoly(mask, [contour], 1, offset=(1-x, 1-y))
        distance = cv.distanceTransform(mask, cv.DIST_L2, 5)
        inside = distance > 1
        if inside.sum() < 30:
            continue
        patch = image[roi]
        gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
        low, high = np.percentile(gray[inside], (10, 85))
        # Meter each side separately. Skip featureless shadows and well-lit eyes.
        if high-low < 12 or high >= 120:
            continue
        strength = min(1., (120-high)/50)
        feather = np.clip((distance-1) / (.06*w), 0, 1)
        # Use one multiplier for all channels. Roll off before highlights and
        # anchor deep blacks, including the pupil. No sharpening or synthesis.
        peak = patch.max(axis=2).astype(np.float32)
        lift = np.clip(.36*(peak-8), 0, 16) * np.clip((160-peak)/80, 0, 1)
        gain = 1 + strength * feather * lift / np.maximum(peak, 1)
        corrected = np.rint(patch * gain[:, :, None]).astype(np.uint8)
        if not np.array_equal(corrected, patch):
            if out is image:
                out = image.copy()
            out[roi] = corrected
    return out
