"""Catalogue transmission and bounded detail recovery for deep previews."""
from dataclasses import replace

import cv2 as cv
import numpy as np

from .render import _tinted_glass
from .face import Reject
from .profile_refine import _verify
from .texture_recovery import recover


def transmission(rgb, glass, skin):
    """Estimate transmission from a catalogue lens photographed over white.

    The low-frequency reflected component stays neutral on grey sunglasses.
    A saturated lens transmits substantially less blue than amber. Preserve
    the actual catalogue gradient and the exact original background.
    """
    original = _tinted_glass(rgb, glass, skin)
    if skin is None:
        return original
    light = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY)
    chroma = cv.GaussianBlur(np.ptp(glass, axis=2).astype(np.float32), (0, 0), 2)
    colour = np.clip((chroma-20.)/95., 0., 1.)[..., None]
    # Avoid a warm cast behind smoke lenses. The catalogue supplies the
    # hue and gradient, the face supplies the spatial variation in light.
    gray = light[..., None] / 255.
    neutral = .14*rgb + .86*glass*(.25 + .75*gray)
    illumination = .70*(rgb/255.) + .30*gray
    saturated = .10*rgb + .90*glass*(.15 + .85*illumination)
    photo = neutral + colour*(saturated-neutral)
    return original + np.clip(skin, 0, 1)[..., None]*(photo-original)


def structure(view):
    """Restore existing edge contrast without transferring new facial detail."""
    if view.skin is None or view.hair is None:
        return view
    rgb = view.image
    gray = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv.GaussianBlur(gray, (0,0), .75)
    band = smooth-cv.GaussianBlur(gray, (0,0), 2.1)
    fine = gray-smooth
    energy = cv.blur(band*band, (9,9))
    support = np.clip((energy-.75*cv.blur(fine*fine, (9,9)))/(energy+3.), 0., 1.)
    mask = np.clip((np.maximum(view.hair, view.skin)-.45)*2., 0., 1.)
    mask = cv.erode(mask, np.ones((7,7),np.uint8))
    # No second enhancement at the lip seam or in a backlit eye.
    if len(view.points) >= 478:
        p = view.points[:, :2]
        height = np.linalg.norm(p[10]-p[152])
        for ids, rx, ry in (([13, 14], .16, .075), ([33,133], .10, .046),
                            ([263,362], .10, .046)):
            center = tuple(np.rint(p[ids].mean(axis=0)).astype(int))
            cv.ellipse(mask, center, (int(rx*height),int(ry*height)), 0, 0, 360, 0, -1)
    feather = np.minimum(mask, cv.GaussianBlur(mask,(0,0),2.))
    change = np.clip(.54*band+.42*fine, -10., 10.)*support*feather
    # Only restore structure inside the original range, without coloured edges.
    change = np.clip(change, cv.erode(gray,None)-gray, cv.dilate(gray,None)-gray)
    b,g,r = cv.split(rgb)
    offset = np.clip(np.rint(change), -cv.min(cv.min(b,g),r).astype(np.float32),
                     255-cv.max(cv.max(b,g),r))
    return replace(view, image=(rgb+offset[...,None]).astype(np.uint8))


def front_finish(reader, ref, view):
    """Keep the original reference for the side model and all pose decisions."""
    edited = structure(view)
    if edited is view:
        return view
    try:
        score = float(ref @ reader.feature(edited.image,view.points))
        if np.isfinite(score) and score >= max(.48, view.identity-.005):
            return replace(edited, identity=score)
    except (cv.error, Reject):
        pass
    return view


def side_finish(reader, ref, front, view, *, reference=None):
    """Keep geometry fixed and check the actual pixels before adding lenses."""
    if view.skin is None or view.hair is None:
        return None
    detailed = recover(front, view)
    textured = structure(detailed)
    image = cv.addWeighted(detailed.image, .56, textured.image, .44, 0)
    if np.array_equal(image, view.image):
        return None
    original = front if reference is None else reference
    source = replace(original, points=reader.landmarks(original.image))
    before = replace(view, points=reader.landmarks(view.image))
    return _verify(reader, ref, source, view, before, image, texture_only=True)
