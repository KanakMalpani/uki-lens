"""Data-free lower-face motion experiment. Never loaded by the app.

Use the original 21-point motion state for every trial. Strength zero is
the baseline. The local sweep stays within +/-6% of learned rotating depth.
"""

STRENGTHS = (-.06, -.03, .03, .06)

# At the checkpoint's final normalization bias the canonical (x,y,z) values
# are (-.34,.14,.10), (.35,.07,.15), (.05,.31,.28). These are hypotheses
# for lateral and lower central motion controls, not anatomical landmarks.
_LOWER = (3, 4, 5)


def calibrate(state, strength: float):
    """Move a signed share of each selected Z projection from kp to exp.

    Studio renders kp @ R + exp, so equal and opposite edits preserve the
    sum at R=I. On a turn the displacement before scaling is delta @ (I-R).
    Both weights and biases participate. Unedited tensors are shared.
    """
    if not -.06 <= strength <= .06:
        raise ValueError("Jaw strength must be within [-0.06, 0.06]")
    variant = dict(state)
    for suffix, shape in (("weight", (63, 768)), ("bias", (63,))):
        kp, exp = "detector.fc_kp." + suffix, "detector.fc_exp." + suffix
        for key in (kp, exp):
            if key not in state or tuple(state[key].shape) != shape:
                raise ValueError("Unexpected LivePortrait motion head")
            variant[key] = state[key].clone()
        for point in _LOWER:
            row = 3 * point + 2
            delta = strength * state[kp][row]
            variant[kp][row] -= delta
            variant[exp][row] += delta
    return variant
