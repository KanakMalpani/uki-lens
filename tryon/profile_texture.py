"""Reproject fine detail from the visible side of this request's source."""
from functools import lru_cache

import cv2 as cv
import numpy as np
import mediapipe as mp

face_mesh = mp.solutions.face_mesh


@lru_cache(maxsize=1)
def _triangles():
    # Cache only the static topology. The provided edges have no fixed order.
    neighbours = [set() for _ in range(468)]
    for i, j in face_mesh.FACEMESH_TESSELATION:
        neighbours[i].add(j)
        neighbours[j].add(i)
    return np.array([(i,j,k) for i in range(468) for j in neighbours[i] if i < j
                     for k in neighbours[i] & neighbours[j] if j < k])


def _area(triangles):
    u = triangles[:,1] - triangles[:,0]
    v = triangles[:,2] - triangles[:,0]
    return u[:,0] * v[:,1] - u[:,1] * v[:,0]


def _source_detail(image):
    """Keep resolved texture while damping pixel noise and broad facial edges."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    mid = cv.GaussianBlur(gray, (0, 0), .75)
    base = cv.GaussianBlur(mid, (0, 0), 1.55)
    # Random sensor noise mostly disappears at the first scale. Require
    # variation across nearby pixels before restoring the finest frequencies.
    fine = gray - mid
    band = mid - base
    signal = cv.boxFilter(band * band, -1, (9, 9))
    noise = cv.boxFilter(fine * fine, -1, (9, 9))
    confidence = np.clip((signal - .18 * noise) / (signal + 1), 0, 1)
    # Retain dense, high-contrast detail even at the sampling limit.
    confidence = np.maximum(confidence, np.clip((noise - 100) / 300, 0, 1))
    gx = cv.Sobel(base, cv.CV_32F, 1, 0, scale=.125)
    gy = cv.Sobel(base, cv.CV_32F, 0, 1, scale=.125)
    confidence = np.sqrt(confidence) * 64 / (64 + gx * gx + gy * gy)
    return confidence * np.clip(fine + .85 * band, -16, 16)


def surface_detail(source, view, *, resampling=False):
    """Transfer luminance detail into visible skin, independently of any pose warp."""
    a, b = source.points, view.points
    if (view.skin is None or view.hair is None or not view.angle
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        return view.image
    tris = _triangles()
    start, end = a[tris, :2], b[tris, :2]
    area = _area(start)
    scale = _area(end) / np.maximum(abs(area), 1) * np.sign(area)
    near = (start[:, :, 0].mean(axis=1) - a[1, 0]) * np.sign(view.angle) < 8
    keep = near & (scale > .38) & (scale < 2.3)
    if not keep.any():
        return view.image

    # Rasterize triangle IDs together and evaluate each inverse affine map
    # only inside the visible crop. No per-request arrays are cached.
    start, end = start[keep].astype(np.float32), end[keep].astype(np.float32)
    height, width = view.image.shape[:2]
    x, y = np.maximum(np.floor(end.min(axis=(0, 1))).astype(int) - 2, 0)
    right, bottom = np.minimum(np.ceil(end.max(axis=(0, 1))).astype(int) + 3, [width, height])
    if x >= right or y >= bottom:
        return view.image
    crop = np.s_[y:bottom, x:right]
    end -= (x, y)
    labels = np.zeros((bottom - y, right - x), np.int32)
    matrices = np.zeros((len(end) + 1, 2, 3), np.float32)
    for i, (s, t) in enumerate(zip(start, end), 1):
        cv.fillConvexPoly(labels, np.rint(t).astype(np.int32), i)
        matrices[i] = cv.getAffineTransform(t, s)
    rows, cols = labels.nonzero()
    transforms = matrices[labels[rows, cols]]
    mapping = np.zeros((*labels.shape, 2), np.float32)
    mapping[rows, cols] = (transforms[:, :, 0] * cols[:, None].astype(np.float32)
                           + transforms[:, :, 1] * rows[:, None].astype(np.float32)
                           + transforms[:, :, 2])

    valid = (labels > 0).astype(np.float32)
    for edges in (face_mesh.FACEMESH_LEFT_EYE, face_mesh.FACEMESH_RIGHT_EYE, face_mesh.FACEMESH_LIPS):
        points = b[list({i for edge in edges for i in edge}), :2].astype(np.int32)
        cv.fillConvexPoly(valid, cv.convexHull(points - np.int32([x, y])), 0)
    # The geometry correction will resample this layer again. Use the
    # established lower gain and wider frequency band in that path.
    kernel = 5 if resampling else 9
    core = cv.erode(valid, np.ones((kernel, kernel), np.uint8))
    soft = cv.GaussianBlur(core, (0, 0), 2)
    if resampling:
        gray = cv.cvtColor(source.image, cv.COLOR_BGR2GRAY).astype(np.float32)
        fine = gray - cv.GaussianBlur(gray, (0, 0), 2.2)
        detail = cv.remap(fine, mapping, None, cv.INTER_LINEAR)
        weight = soft * valid * view.skin[crop] * (1 - view.hair[crop])
        result = view.image.copy()
        delta = .55 * np.clip(detail, -17, 17) * weight
        result[crop] = np.clip(view.image[crop] + delta[:, :, None] + .5, 0, 255)
        return result
    valid = core
    mask = soft * valid * view.skin[crop] * (1 - view.hair[crop])
    texture = cv.remap(_source_detail(source.image), mapping, None, cv.INTER_LINEAR)
    # Remove the local bias from foreshortening and clipping after resampling.
    detail = texture - cv.GaussianBlur(texture, (0, 0), 2)
    delta = np.rint(np.clip(1.22 * detail, -10, 10) * mask)
    pixels = view.image[crop]
    # Apply one shared offset, including near saturation, to preserve chroma.
    blue, green, red = cv.split(pixels)
    delta = np.clip(delta, -cv.min(cv.min(blue, green), red).astype(np.float32),
                    255 - cv.max(cv.max(blue, green), red))
    result = view.image.copy()
    result[crop] = pixels.astype(np.float32) + delta[:, :, None]
    return result
