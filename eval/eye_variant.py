"""Local, data-free LivePortrait eye spacing experiment. No checkpoint writes."""
import math


STRENGTHS = (-.02, -.01, .01, .02)
_EYE_X = (3 * 11, 3 * 15)


def calibrate_depth(state, strength: float):
    """Move both eye controls in depth by a fraction of their learned span.

    At upright yaw the horizontal change is proportional to sin(yaw),
    reversing direction on opposite turns. Pairwise spacing stays fixed.
    """
    if not -.04 <= strength <= .04:
        raise ValueError("Eye depth strength must be between -0.04 and 0.04")
    variant = dict(state)
    a, b = _EYE_X
    for suffix, shape in (("weight", (63, 768)), ("bias", (63,))):
        kp, exp = "detector.fc_kp." + suffix, "detector.fc_exp." + suffix
        if any(key not in state or tuple(state[key].shape) != shape for key in (kp, exp)):
            raise ValueError("Unexpected LivePortrait motion head")
        delta = strength * (state[kp][b] - state[kp][a])
        variant[kp], variant[exp] = state[kp].clone(), state[exp].clone()
        for row in (a + 2, b + 2):
            variant[kp][row] += delta
            variant[exp][row] -= delta
    return variant


def calibrate(state, strength: float):
    """Rescale the rotating eye span by exp(-strength), keeping the centre fixed.

    For each linear head coefficient (including the bias), transfer equal and
    opposite x offsets from kp to exp. At R=I this leaves kp @ R + exp intact.
    Positive strength reduces foreshortening on yaw, negative increases it.
    The centroid is unchanged for any pose. This is a hypothesis about latent
    controls, not a measurement of the subject's anatomy.

    Build each candidate from the original state. Unedited tensors are shared.
    Reload the original to undo exactly, or negate strength to invert within
    floating-point precision.
    """
    if not -.02 <= strength <= .02:
        raise ValueError("Eye span strength must be between -0.02 and 0.02")
    variant = dict(state)
    a, b = _EYE_X
    fraction = -.5 * math.expm1(-strength)
    for suffix, shape in (("weight", (63, 768)), ("bias", (63,))):
        kp, exp = "detector.fc_kp." + suffix, "detector.fc_exp." + suffix
        if any(key not in state or tuple(state[key].shape) != shape for key in (kp, exp)):
            raise ValueError("Unexpected LivePortrait motion head")
        delta = fraction * (state[kp][a] - state[kp][b])
        variant[kp], variant[exp] = state[kp].clone(), state[exp].clone()
        variant[kp][a] -= delta
        variant[kp][b] += delta
        variant[exp][a] += delta
        variant[exp][b] -= delta
    return variant
