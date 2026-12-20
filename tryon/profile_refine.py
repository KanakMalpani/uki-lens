"""Bounded corrections for drift in generated profiles, before frame placement."""
from dataclasses import replace
import math

import cv2 as cv
import numpy as np

from .expression import expression_error
from .face import yaw
from .jaw import adjust_jaw, apply_mouth_lift, jaw_error, jaw_shift, mouth_lift
from .profile_likeness import eye_detail_error, eye_error, gaze_drift, shape_error
from .profile_texture import surface_detail


def _field(source, view, *, single, gentle=False, lift=0):
    """Build a single inverse map with disjoint support at the near eye and jaw."""
    p = view.points
    height = np.linalg.norm(p[152] - p[10])
    original_height = np.linalg.norm(source.points[152] - source.points[10])
    if (min(height, original_height) < 100 or abs(p[152,0] - p[10,0]) > .4 * height
            or not np.isfinite(p).all() or not np.isfinite(source.points).all()):
        return None
    # A real side photo already includes parallax. Never steer its gaze.
    drift = gaze_drift(source, view) if single else None
    eye = (drift is not None and .115 < drift < .4
           and eye_detail_error(source, view) is not None)
    change = jaw_shift(source, view)
    jaw = (change is not None and .015 <= abs(change) <= .07
           and jaw_error(source, view) >= .016)
    if not eye and not jaw and not lift:
        return None

    side = np.sign(view.angle)
    y, x = np.indices(view.image.shape[:2], dtype=np.float32)
    mx, my = x.copy(), y.copy()
    if lift:
        apply_mouth_lift(view, my, lift)
    elif jaw and abs(change) >= .04:
        adjust_jaw(source, view, mx, my, change, gentle=gentle)
    elif jaw:
        # Mild drift only needs the original cheek counterbalance.
        cx, cy = p[152,:2]
        length = height * np.clip((.4 if gentle else .6) * change, -.025, .025)
        radius = ((x-cx)/(.36*height))**2 + ((y-cy-length)/(.42*height))**2
        chin = np.maximum(1-radius, 0)**2 * np.clip((y-p[14,1])/(.17*height), 0, 1)
        cheek = p[132 if side > 0 else 361, 0]
        centre = .45 * cheek + .55 * cx
        radius = ((x-centre)/(.42*height))**2 + ((y-cy)/(.30*height))**2
        my -= length * chin
        my += length * .57 * np.maximum(1-radius, 0)**2
        mx += length * .08 * side * chin

    if eye:
        if side > 0:
            outer, inner, iris, upper, lower = 33, 133, 468, [160,159,158], [144,145,153]
        else:
            outer, inner, iris, upper, lower = 263, 362, 473, [387,386,385], [373,374,380]
        width = abs(p[inner,0] - p[outer,0])
        cx, cy = p[iris,:2]
        gap = np.median(p[lower,1] - p[upper,1])
        original = np.median(source.points[lower,1] - source.points[upper,1])
        if width >= 16 and min(gap, original) >= 5:
            # Keep some apparent iris displacement due to head rotation.
            shift = min(drift - .085, .105) * width * side
            opening = np.clip(original / original_height * height / gap - 1, -.10, .16)
            radius = ((x-cx+shift)/(.62*width))**2 + ((y-cy)/(.085*height))**2
            weight = np.maximum(1-radius, 0)**2
            strength = .5 if lift else (.75 if gentle else 1.15)
            mx += weight * shift * strength
            my -= weight * (y-cy) * opening * strength
    return mx, my


def _improved(source, before, after, *, lift=False, texture_only=False):
    """A small landmark fluctuation alone is insufficient for changing a portrait."""
    face_gain = shape_error(source, before) - shape_error(source, after)
    jaw0, jaw1 = jaw_error(source, before), jaw_error(source, after)
    jaw_gain = jaw0 - jaw1 if jaw0 and jaw1 else 0.
    eye0, eye1 = eye_detail_error(source, before), eye_detail_error(source, after)
    gaze0, gaze1 = gaze_drift(source, before), gaze_drift(source, after)
    if eye0 is not None and eye1 is None:
        return False
    detail_gain = eye0 - eye1 if None not in (eye0, eye1) else 0.
    lid_gain = eye_error(source, before) - eye_error(source, after)
    if gaze0 is not None and (gaze1 is None or gaze1 < -.05):
        return False
    gaze_gain = gaze0 - gaze1 if None not in (gaze0, gaze1) else 0.
    mouth0, mouth1 = expression_error(source, before)[0], expression_error(source, after)[0]
    if ((mouth0 and not mouth1) or mouth1 > mouth0 + .004 or (jaw0 and not jaw1)
            or face_gain < -.006 or jaw_gain < -.004 or detail_gain < -.025
            or lid_gain < -.04 or gaze_gain < -.025):
        return False
    if texture_only:
        return True
    if lift:
        # Check both the chin deficit and the overall proportions. A better
        # gaze alone cannot justify changing the position of the mouth.
        return (jaw_gain >= .003 and face_gain >= .003 and 0 < mouth1 <= mouth0
                and gaze_gain >= 0 and detail_gain >= -.02 and lid_gain >= -.02)
    return (gaze_gain >= .04 or detail_gain >= .03 or lid_gain >= .05
            or jaw_gain >= .008 or face_gain >= .01)


def refine_profile(vision, ref, source, view, *, single):
    """Measure lit pixels on both sides of the comparison. Preserve rigid fit anchors."""
    source = replace(source, points=vision.landmarks(source.image))
    before = replace(view, points=vision.landmarks(view.image))
    textured = single and view.skin is not None and view.hair is not None
    change = jaw_shift(source, before) if textured else None
    lift = mouth_lift(source, before, change)
    drift = gaze_drift(source, before) if lift else None
    # Preserve both existing gaze attempts. Only combine a small eye shift
    # with a mouth lift on the retry when the usual jaw map is out of range.
    steer_eye = drift is not None and .115 < drift < .4
    primary = lift if not steer_eye else 0
    retry = lift if steer_eye and change > .07 else 0
    for gentle in ([False, True] if textured else [True]):
        amount = retry if gentle else primary
        field = _field(source, before, single=single, gentle=gentle, lift=amount)
        if field is None:
            break
        pixels = view.image if gentle else surface_detail(source, before, resampling=True)
        image = cv.remap(pixels, *field,
                         cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        verified = _verify(vision, ref, source, view, before, image, lift=bool(amount))
        if verified is not None:
            return verified
    # A face can have the correct shape but lose detail in the decoder.
    # Test texture separately without moving a single fitting landmark.
    if textured:
        pixels = surface_detail(source, before)
        if np.array_equal(pixels, view.image):
            return None
        similarity = float(ref @ vision.feature(pixels, view.points))
        if math.isfinite(similarity) and similarity >= max(.48, view.identity - .005):
            return replace(view, image=pixels, identity=similarity)
    return None


def _verify(vision, ref, source, view, before, image, *, lift=False, texture_only=False):
    points = vision.landmarks(image)
    if (not np.isfinite(points).all() or abs(yaw(points) - view.angle) > 2.5
            or shape_error(source, replace(view,points=points)) > .115):
        return None
    after = replace(view, image=image, points=points)
    if not _improved(source, before, after, lift=lift, texture_only=texture_only):
        return None
    # Hold alignment fixed to separate a change in identity from detector jitter.
    original = float(ref @ vision.feature(view.image, view.points))
    match = float(ref @ vision.feature(image, view.points))
    if (not math.isfinite(match) or not math.isfinite(original)
            or match < max(.48, original - .01)):
        return None
    score = float(ref @ vision.feature(image, points))
    if not math.isfinite(score) or score < max(.48,view.identity - (.009 if texture_only else .02)):
        return None
    if lift and (match < original or score < view.identity):
        return None
    return replace(view, image=image, identity=min(match, score))
