"""Spend a single cached portrait retry on joint face and eye drift."""
import math

from .expression import expression_error
from .jaw import jaw_error
from .profile_likeness import eye_detail_error


def identity_retry(front, measured, target):
    """Return a positive motion command and gaze, or leave normal retries alone.

    The measured yaw often falls several degrees short of the motion command.
    Keep the normal likeness recovery and avoid easing a turn already near
    the lower limit. Only the single-selfie path calls this function.
    """
    view, shape, lids, drift = measured
    if target != 60 or abs(view.angle) < 52 or view.identity < .54:
        return None
    # Don't add work to a one-pass result. This only redirects an existing
    # retry for low similarity, proportion changes, lid drift or crowded gaze.
    crowded = drift is not None and drift > .245
    if view.identity >= .65 and shape <= .065 and lids <= .20 and not crowded:
        return None
    jaw = jaw_error(front, view)
    mouth = expression_error(front, view)[0]
    if jaw < .025 or not mouth:
        return None
    # A dissimilar eye alone already gets a dedicated gaze retry. Ease the
    # entire portrait only when the lower face also departs from the selfie.
    detail = eye_detail_error(front, view)
    if detail is None or not (crowded or lids > .20 or detail > .20):
        return None
    # When both mouth shape and facial proportions are unstable, changing
    # the camera at the same time as the eyes can amplify expression drift.
    if crowded and shape > .065 and mouth > .02:
        return target, .012
    gaze = 0.
    if crowded:
        gaze = .017 if drift > .36 or lids > .20 else .012
    return (55 if abs(view.angle) >= 55 else 57), gaze


def prefer_identity(front, first, other, target):
    """Compare complete poses. Never count a missing measurement as a gain."""
    view, shape, lids, drift = first
    retry, new_shape, new_lids, new_drift = other
    # Accept a borderline 50-degree estimate only if the turn was already
    # shallow and the change costs at most three degrees of measured yaw.
    floor = max(target - 10.5, min(target - 10, abs(view.angle) - 3))
    if (view.angle * retry.angle <= 0 or not floor <= abs(retry.angle) <= target + 13
            or not math.isfinite(retry.identity) or retry.identity < max(.48, view.identity - .01)
            or new_shape > shape + .008 or new_lids > lids + .04):
        return False

    jaw, new_jaw = jaw_error(front, view), jaw_error(front, retry)
    mouth, new_mouth = expression_error(front, view)[0], expression_error(front, retry)[0]
    detail, new_detail = eye_detail_error(front, view), eye_detail_error(front, retry)
    if (not jaw or not new_jaw or not mouth or not new_mouth
            or detail is None or new_detail is None
            or new_jaw > jaw + .004 or new_mouth > mouth + .004 or new_detail > detail + .025):
        return False

    gaze_gain = 0.
    if drift is not None:
        if new_drift is None or not -.05 <= new_drift <= drift + .025:
            return False
        # Some displacement is expected from normal parallax at this yaw.
        gaze_gain = max(0., drift - .10) - max(0., new_drift - .10)

    # A few pixels of detector jitter should not turn a well-matched face
    # towards the camera. Require a meaningful anatomical improvement.
    return (jaw - new_jaw >= .006 or mouth - new_mouth >= .006
            or detail - new_detail >= .04 or lids - new_lids >= .06
            or gaze_gain >= .08 or retry.identity - view.identity >= .045)
