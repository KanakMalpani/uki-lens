"""Condition only the neural turn input when the aligned source ends in a shirt."""
import cv2 as cv
import numpy as np


def _fabric_strip(image, cloth):
    # The alignment warp and bystander isolation both leave *exactly* white
    # padding. Require a straight boundary continuing through the last 96 rows.
    if image[-96:, :6].min() != 255:
        return None
    edge = (image[-220:, :200].min(axis=2) < 253).argmax(axis=1)
    tail = edge[-96:]
    if tail.min() < 7 or tail.max() > 158:
        return None
    y = np.arange(-219, 1, dtype=np.float32)
    slope = (np.mean(tail[-16:])-np.mean(tail[:16])) / 80
    line = slope*y + np.median(tail-slope*y[-96:])
    if abs(slope) > .18 or np.max(abs(tail-line[-96:])) > 3:
        return None
    # Fetch a narrow, contiguous band of verified fabric, never the collar,
    # hair, wall or a bystander. Do not reflect an entire side of the photo.
    x = np.maximum(0, np.rint(line).astype(int))
    support = cloth[np.arange(-220, 0)[:, None], x[:, None]+np.arange(8, 25)]
    solid = (support.min(axis=1) > .72) & (abs(edge-line) < 4) & (edge > 5)
    end = np.flatnonzero(solid).max(initial=-1)+1
    start = np.flatnonzero(~solid[:end]).max(initial=-1)+1
    if end < 216 or end-start < 68 or start < 2:
        return None
    # A thin strip between long hair and padding is not a reliable shoulder.
    # Confirm that the garment continues inward for at least one patch.
    rows = np.arange(start, end)
    inner = cloth[rows[:, None]-220, x[rows, None]+np.arange(25, 96)]
    if inner.mean() < .78:
        return None
    return x, start, end


def pose_input(base, masks):
    """Return a separate 640-square BGR pose source or the unchanged input.

    Only pass the result to the neural encoder. All frontal renders, identity
    checks and analysis masks must continue to use the original source.
    """
    if masks is None or masks.source is not base or base.shape != (640,640,3):
        return base
    cloth = masks.masks[4].numpy_view()
    output = None
    for step in (1, -1):
        src = base[:, ::step]
        candidate = _fabric_strip(src, cloth[:, ::step])
        if candidate is None:
            continue
        if output is None:
            # Remove the vertical wall-to-white discontinuity above the cut.
            # Keep all uncertain boundaries and facial detail intact.
            bg = masks.masks[0].numpy_view()
            weight = np.clip((bg-.65)/.24, 0, 1)
            bright = cv.multiply(255-base, cv.merge([weight]*3), dtype=cv.CV_8U)
            output = cv.add(base, bright)
        edge, start, end = candidate
        rows = np.arange(start, end)
        fabric = src[rows[:, None]-220, edge[rows, None]+np.arange(8, 25)]
        band = output[:, ::step][start-220:, :edge[start:].max()+6]
        y, x = np.indices(band.shape[:2], dtype=np.float32)
        distance = edge[start:, None].astype(np.float32)-x
        # Continue the strip down a shoulder slope, sampling only real
        # fabric. Feather over the warp's narrow white interpolation fringe.
        row = y - .5*np.maximum(distance, 0)
        sample = cv.remap(fabric, .13*distance, row, cv.INTER_LINEAR,
                          borderMode=cv.BORDER_REPLICATE)
        blend = np.clip(np.minimum(row+2, distance+6)/5, 0, 1)
        band[:] = np.rint(band*(1-blend[:, :, None])+sample*blend[:, :, None])
    return base if output is None else output


def shoulder_weights(base, repaired, shape, masks):
    """Limit replacement features to the observed change near the shirt."""
    delta = cv.absdiff(base, repaired).max(axis=2)
    # Background cleanup above the shirt is for the second encoder only.
    # Keep appearance, motion and expression on the original source.
    delta[:-220] = 0
    small = cv.resize(delta, shape[::-1], interpolation=cv.INTER_AREA)
    support = cv.dilate((small > 10).astype(np.float32), np.ones((7, 7), np.uint8))
    # Dilation and feathering can spill onto the cheek or the hair ends.
    # Apply the semantic guard *after* feathering, including in mixed cells.
    allowed = masks.masks[0].numpy_view() + masks.masks[4].numpy_view()
    valid = cv.resize(allowed, shape[::-1], interpolation=cv.INTER_AREA)
    return cv.GaussianBlur(support, (9, 9), 1.8) * np.clip((valid-.55)/.25, 0, 1)
