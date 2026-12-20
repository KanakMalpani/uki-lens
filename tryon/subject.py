"""Conservative fallback for a close selfie with a distant bystander."""
import cv2 as cv
import mediapipe as mp
import numpy as np


def _bounds(detection, w, h):
    box = detection.location_data.relative_bounding_box
    return np.array([[box.xmin, box.ymin],
                     [box.xmin + box.width, box.ymin + box.height]]) * [w, h]


def _separate(main, other):
    # Both dimensions must agree. A narrow profile alone can look far away.
    size = main[1] - main[0]
    small = other[1] - other[0]
    gap = max(main[0, 0] - other[1, 0], other[0, 0] - main[1, 0])
    return np.all((small > 0) & (small <= .45 * size)) and gap >= .08 * size[0]


def _meshes(mesh, crop, left, top):
    faces = mesh.process(cv.cvtColor(crop, cv.COLOR_BGR2RGB)).multi_face_landmarks
    h, w = crop.shape[:2]
    return [np.array([(p.x*w + left, p.y*h + top, p.z*w) for p in f.landmark],
                     np.float32) for f in faces or ()]


def _extend_shoulder(clean, cloth, edge, nose, side):
    """Continue a cropped shoulder only from a solid strip of retained fabric."""
    width = round(.22 * side)
    seam = edge - max(3, round(.025 * side))
    reach = min(round(.34 * side), clean.shape[1] - seam)
    if width < 8 or seam < width or reach < width:
        return
    # Require uninterrupted clothing to the lower border. Never sample
    # uncertain pixels from the segmentation model's padded bottom rows.
    strip = slice(seam-width, seam)
    solid = (cloth[:, strip] > .75).all(axis=1)
    end = np.flatnonzero(solid).max(initial=-1) + 1
    if len(clean) - end > .04 * side:
        return
    start = np.flatnonzero(~solid[:end]).max(initial=-1) + 1
    if start < nose or start > nose + .45 * side or end - start < width:
        return
    # Mirror only the verified interior. Let the shoulder slope away from
    # the neck, then feather into white before the end of the extension.
    fabric = clean[start:end, strip][:, ::-1]
    height = len(clean) - start
    y, x = np.indices((height, reach), dtype=np.float32)
    row = y - .65*x
    patch = cv.remap(fabric, x * ((width-1)/(reach-1)), row, cv.INTER_LINEAR,
                     borderMode=cv.BORDER_REPLICATE)
    fade = np.clip(np.minimum(row+1, reach-1-x) / max(2, .035*side), 0, 1)
    clean[start:, seam:seam+reach] = 255 - (255 - patch)*fade[:, :, None]


def _silhouette(im, segment, main, other, side, *, clip=None):
    """Keep only the connected subject at the nose, using original pixel values."""
    x, y = main[[468, 473], :2].mean(0).astype(int)
    r = int(1.4 * side)
    left, top = max(0, x-r), max(0, y-r)
    region = im[top:y+r, left:x+r]
    h, w = region.shape[:2]
    scale = 640 / max(h, w)
    small = cv.resize(region, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    if cv.mean(small)[1] < 110:
        small = cv.LUT(small, ((np.arange(256)/255)**.52*255).astype(np.uint8))
    result = segment.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                      data=cv.cvtColor(small, cv.COLOR_BGR2RGB)))
    bg = result.confidence_masks[0].numpy_view()
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mask = cv.morphologyEx((bg < .36).astype(np.uint8), cv.MORPH_OPEN, kernel)
    _, labels = cv.connectedComponents(mask)
    u, v = ((main[:, :2] - [left, top]) * scale).astype(int).T
    if np.any((u < 0) | (v < 0) | (u >= labels.shape[1]) | (v >= labels.shape[0])):
        return None
    person = labels[v[1], u[1]]
    if not person or (labels[v, u] == person).mean() < .95:
        return None
    matte = cv.morphologyEx((labels == person).astype(np.uint8)*255, cv.MORPH_CLOSE, kernel)
    if clip is not None:
        # Shoulders may connect below the faces. Demand clear space along
        # the forehead, eyes and nose before excluding the entire outer strip.
        edge = int((clip - left) * scale)
        pad = max(2, int(.04 * side * scale))
        if (not pad <= edge < matte.shape[1] - pad or v[10] >= v[1]
                or matte[v[10]:v[1]+1, edge-pad:edge+pad].any()):
            return None
        strip = slice(edge, None) if clip > x else slice(None, edge+1)
        matte[:, strip] = 0
    # Reject if the silhouette reaches the bystander's facial region.
    (x0, y0), (x1, y1) = ((other - [left, top]) * scale).astype(int)
    if matte[max(0, y0):max(0, y1+1), max(0, x0):max(0, x1+1)].any():
        return None
    matte = cv.GaussianBlur(matte, (7, 7), 1.3)
    alpha = cv.resize(matte, (w, h))[:, :, None].astype(np.float32) / 255
    clean = np.full_like(im, 255)
    clean[top:y+r, left:x+r] = 255 - (255 - region)*alpha
    if clip is not None:
        # Resampling and feathering must not reintroduce the discarded strip.
        clean[:, slice(clip, None) if clip > x else slice(None, clip+1)] = 255
        if len(result.confidence_masks) > 4:
            cloth = cv.resize(result.confidence_masks[4].numpy_view(), (w, h))
            portrait = clean[top:y+r, left:x+r]
            border = clip - left
            if clip < x:
                portrait, cloth, border = portrait[:, ::-1], cloth[:, ::-1], w-1-border
            _extend_shoulder(portrait, cloth, border, main[1, 1]-top, side)
    # Eliminate even a soft, interpolated edge inside the original box.
    x0, y0 = other[0].astype(int)
    x1, y1 = np.ceil(other[1]).astype(int)
    clean[y0:y1+1, x0:x1+1] = 255
    return clean


def isolate_foreground(im, candidates, detector, mesh, segment):
    """Return a masked image, full-image points and detector size, or None.

    Only call after an input failure. Require two meshes unless the second
    detection lies entirely outside the crop used to verify the subject.
    """
    if not candidates or len(candidates) > 2:
        return None
    h, w = im.shape[:2]
    detections = sorted(candidates, key=lambda d: d.location_data.relative_bounding_box.width,
                        reverse=True)
    box = _bounds(detections[0], w, h)
    side = max(box[1] - box[0])
    x, y = box.mean(0).astype(int)
    if not (.35*w <= x <= .65*w and .18*h <= y <= .7*h and
            .30*min(h, w) <= side <= .75*min(h, w) and detections[0].score[0] >= .65):
        return None
    if len(detections) == 2:
        second = _bounds(detections[1], w, h)
        if not _separate(box, second):
            return None

    r = int(1.12*side)
    left, top = max(0, x-r), max(0, y-r)
    crop = im[top:y+r, left:x+r]
    faces = _meshes(mesh, crop, left, top)
    if not faces or len(faces) > 2 or not np.isfinite(faces).all():
        return None
    faces.sort(key=lambda p: np.ptp(p[:, 0]), reverse=True)
    main = faces[0]
    boxes = [np.array([p[:, :2].min(0), p[:, :2].max(0)]) for p in faces]
    for bounds in boxes:
        if (np.any(bounds[0] <= [left, top]) or
                np.any(bounds[1] >= [left + crop.shape[1], top + crop.shape[0]])):
            return None
    a = boxes[0]
    if not (np.all(a[1] - a[0] > .60*side)
            and np.linalg.norm(a.mean(0) - box.mean(0)) < .17*side):
        return None
    clip = None
    if len(faces) == 2:
        b = boxes[1]
        if side < .32*min(h, w) or not _separate(a, b):
            return None
        if len(detections) == 2 and np.linalg.norm(b.mean(0) - second.mean(0)) > .12*side:
            return None
    else:
        if len(detections) != 2 or detections[0].score[0] < .80:
            return None
        b = second
        # Never infer separation merely because the mesh missed a face.
        # Keep at least one secondary face width clear of the retained area.
        if b[0, 0] >= x+r:
            clip = int(x + .72*side)
            gap = b[0, 0] - clip
        elif b[1, 0] <= left:
            clip = int(x - .72*side)
            gap = clip - b[1, 0]
        else:
            return None
        if (gap < b[1, 0] - b[0, 0]
                or a[0, 0] - .10*side < clip < a[1, 0] + .10*side):
            return None

    clean = _silhouette(im, segment, main, b, side, clip=clip)
    if clean is None:
        return None
    found = detector.process(cv.cvtColor(clean, cv.COLOR_BGR2RGB)).detections
    if not found or len(found) != 1 or not np.all(abs(_bounds(found[0], w, h) - box) <= .18*side):
        return None
    checked = _meshes(mesh, clean[top:y+r, left:x+r], left, top)
    anchors = [468, 473, 1, 61, 291]
    if len(checked) != 1 or not np.isfinite(checked[0]).all():
        return None
    if np.any(abs(checked[0][anchors, :2] - main[anchors, :2]) >= .04*side):
        return None
    return clean, checked[0], side
