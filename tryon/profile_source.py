"""A second encoder crop for a missing side of a single-selfie preview."""
import math
from dataclasses import replace

import cv2 as cv
import numpy as np


def attach_alternate(studio, image, shared, initial=None):
    """Bind a lazy alternative to the request, shared under the GPU lock.

    The driver responds differently to face occupancy in its 256-square
    input. Always sample the original aligned photo. Undo the crop before
    analysis so the same fit, pose and identity checks still apply.
    """
    h, w = image.shape[:2]
    cached = {}

    def alternate(command, *, gaze=0., scale=.91):
        if not math.isfinite(scale) or not .8 <= scale <= 1.25:
            raise ValueError("Invalid profile crop.")
        if scale not in cached:
            matrix = cv.getRotationMatrix2D(((w-1)/2, (h-1)/2), 0, scale)
            source = cv.warpAffine(image, matrix, (w, h), flags=cv.INTER_CUBIC,
                                   borderMode=cv.BORDER_REPLICATE)
            cached[scale] = matrix, studio.prepare_profile(source)
        matrix, render = cached[scale]
        result = render(command, gaze=gaze)
        aligned = cv.warpAffine(result, matrix, (w, h),
                                flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP,
                                borderMode=cv.BORDER_REPLICATE)
        if scale > 1:
            # Enlarging the face excludes the original shoulders and crown.
            # Recover those margins from the same direction of the initial
            # batch, avoiding a repeated border or reflecting the subject.
            context = initial[int(command < 0)] if initial is not None else shared(command)
            def ramp(n):
                edge = (n-1)*(1.-1./scale)/2 + 2
                k = np.arange(n, dtype=np.float32)
                t = np.clip((np.minimum(k,n-1-k)-edge)/max(1., n*.055),0.,1.)
                return t*t*(3.-2.*t)
            weight = np.minimum(ramp(h)[:,None],ramp(w)[None,:])
            aligned = cv.blendLinear(aligned,context,weight,1.-weight)
        return aligned

    shared.alternate = alternate


def _crown_alpha(raw, view):
    """Suppress a straight, flat black photo border above textured hair."""
    h, w = view.image.shape[:2]
    if raw is None or raw.shape != (h,h,3) or w > h:
        return None
    band = h//4
    crop = raw[:band,(h-w)//2:(h-w)//2+w]
    gray = cv.cvtColor(crop,cv.COLOR_BGR2GRAY)
    flat = cv.blur((gray < 7).astype(np.float32),(21,9)) > .86
    # Never clip a dark hairline just because the colour is close to black.
    if flat[:h//8].mean(axis=1).max() < .38 or not (view.hair[:band] > .7).any():
        return None
    texture = cv.absdiff(gray, cv.GaussianBlur(gray,(0,0),2.))
    colour = np.ptp(crop,axis=2)
    observed = ((gray > 7) & (gray < 217) & ((colour > 5) | (texture > 5))
                & (view.hair[:band]>.20))
    solid = cv.blur(observed.astype(np.float32),(13,11)) > .23
    # Isolated highlights and textural edges on a rectangular backdrop
    # should not determine the boundary. Require support below the patch.
    support = cv.morphologyEx(solid.astype(np.uint8),cv.MORPH_CLOSE,np.ones((7,7),np.uint8))
    count, labels, stats, _ = cv.connectedComponentsWithStats(support)
    if count < 2:
        return None
    connected = ((stats[:,cv.CC_STAT_HEIGHT] > .15*band)
                 & (stats[:,cv.CC_STAT_AREA] >= .006*band*w))
    connected[0] = False
    solid &= connected[labels]
    top = np.where(solid.any(axis=0), solid.argmax(axis=0), band)
    if (top < band).sum() < w*.15:
        return None
    # Keep a margin around the observed silhouette, including loose strands.
    top = cv.erode(top[None,:].astype(np.float32), np.ones((1,15),np.uint8))
    top = cv.GaussianBlur(top,(49,1),9)
    alpha = np.clip((np.arange(band,dtype=np.float32)[:,None]-top+14)/12.,0.,1.)
    alpha = np.maximum(alpha, np.clip((np.arange(band,dtype=np.float32)[:,None]-band*.76)/(band*.23),0,1))
    alpha[view.skin[:band]>.2] = 1.
    return alpha


def clean_context(vision, ref, view, *, raw=None):
    """Drop isolated background islands left by segmentation outside the head."""
    if view.skin is None or view.hair is None:
        return view
    foreground = (cv.cvtColor(view.image, cv.COLOR_BGR2GRAY) < 249).astype(np.uint8)
    h,w = foreground.shape
    n, labels, stats, _ = cv.connectedComponentsWithStats(
        cv.dilate(foreground, np.ones((9,9), np.uint8)))
    alpha = _crown_alpha(raw,view)
    if n <= 2 and alpha is None:
        return view
    main = labels[h//2,w//2]
    if not main or stats[main,cv.CC_STAT_AREA] < h*w*.20:
        return view
    # A separated clothing or hair contour adjacent to the subject is
    # ambiguous. Keep a generous buffer around the connected silhouette.
    protected = cv.dilate((labels == main).astype(np.uint8), np.ones((29,29), np.uint8))
    keep = np.zeros(n, bool)
    keep[np.unique(labels[protected > 0])] = True
    keep[0] = True
    keep[stats[:, cv.CC_STAT_AREA] > h*w*.045] = True
    keep[np.unique(labels[(view.skin>.55) | (view.hair>.65)])] = True
    if np.all(keep) and alpha is None:
        return view
    image = view.image.copy()
    image[~keep[labels]] = 255
    if alpha is not None:
        crown = image[:len(alpha)]
        crown[:] = np.rint(255.-(255.-crown)*alpha[...,None])
    score = float(ref @ vision.feature(image, view.points))
    if math.isfinite(score) and score >= max(.48, view.identity-.005):
        return replace(view, image=image, identity=score)
    return view
