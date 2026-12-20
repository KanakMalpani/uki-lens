"""Project the two edges traced from a catalogue side photograph."""
import cv2 as cv
import numpy as np


def shape_arm(mask, start, end, normal, accent, recession):
    """Map the photographed taper from ear (u=0) to hinge (u=1).

    An affine envelope keeps the printed hardware at its original position
    along the shaft. Vary the cross section inside it, including the small
    reduction in apparent height as the shaft recedes from the camera.
    """
    rgb, alpha = accent
    h, w = rgb.shape[:2]
    u = np.linspace(0, 1, w, dtype=np.float32)
    thick = np.linalg.norm(normal)
    taper = accent.taper / (1 + recession*(1-u))
    taper = np.clip(taper, max(.22, 2/thick), 1)
    # Sample the outline at subpixel precision. The edges can be concave
    # around a logo or the transition into a much narrower earpiece.
    cols = np.linspace(0, w-1, min(w, 64), dtype=int)
    axis = end + (start-end)*u[cols,None]
    radius = .5*normal*taper[cols,None]
    contour = np.vstack((axis-radius, (axis+radius)[::-1]))
    # Integrate coverage in a tight box. Rounding each scanline directly
    # makes an almost-horizontal edge step through the enlarged close-up.
    x, y = np.maximum(0, np.floor(contour.min(0)).astype(int)-1)
    x1, y1 = np.minimum(mask.shape[::-1], np.ceil(contour.max(0)).astype(int)+2)
    if x1>x and y1>y:
        coverage = np.zeros((4*(y1-y), 4*(x1-x)), np.uint8)
        outline = np.rint(4*(contour-[x,y])+1.5).astype(np.int32)
        cv.fillPoly(coverage, [outline], 255, cv.LINE_AA)
        mask[y:y1,x:x1] = cv.resize(coverage, (x1-x,y1-y), interpolation=cv.INTER_AREA)

    # Resample across each section only. Use identical pixel centres in
    # the enlarged detail crop and in this reduced portrait texture.
    mid = (h//2-1)*.5
    v = (np.arange(h, dtype=np.float32)-.5)*.5
    sy = 2*(mid+(v[:,None]-mid)/taper)+.5
    sx = np.broadcast_to(np.arange(w, dtype=np.float32), sy.shape)
    surface = cv.remap(rgb, sx, sy, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    arm = cv.resize(surface, (w//2, h//2), interpolation=cv.INTER_AREA)
    return arm, type(accent)(rgb, alpha, taper, accent.broad)
