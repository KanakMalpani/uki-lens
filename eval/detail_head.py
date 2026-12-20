"""Offline, phase-aware weight edits for the final portrait decoder layer."""
from contextlib import contextmanager
from dataclasses import replace
from threading import local
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch
from torch import nn


@torch.no_grad()
def detail_head(original, gain):
    """Add a bounded local contrast residual in full-resolution logit space.

    Fold a separable binomial neighbourhood into the learned filters before
    PixelShuffle. Even and odd output pixels sample different input cells.
    The expanded padding extends features at the outer two output pixels.
    Neither the pose model nor the subsequent catalogue render is changed.
    """
    if not 0 <= gain <= 1:
        raise ValueError("Expected detail gain between 0 and 1")
    if (not isinstance(original, nn.Conv2d) or original.out_channels != 12
            or original.kernel_size != (3, 3) or original.padding != (1, 1)
            or original.groups != 1 or original.bias is None
            or original.stride != (1, 1) or original.dilation != (1, 1)):
        raise ValueError("Expected the 2x RGB decoder projection")
    if not gain:
        return original
    weights, bias = original.weight, original.bias
    head = nn.Conv2d(original.in_channels, 12, 5, padding=2,
                     device=weights.device, dtype=weights.dtype)
    head.weight.zero_()
    head.bias.zero_()
    kernel = (1, 4, 6, 4, 1)
    for phase in range(4):
        y, x = divmod(phase, 2)
        for dy in range(-2, 3):
            sy, py = divmod(y + dy, 2)
            for dx in range(-2, 3):
                sx, px = divmod(x + dx, 2)
                coeff = -gain * kernel[dy+2] * kernel[dx+2] / 256
                if dy == dx == 0:
                    coeff += 1 + gain
                src = 2*py + px
                patch = head.weight[phase::4, :, sy+1:sy+4, sx+1:sx+4]
                patch.add_(weights[src::4], alpha=coeff)
                head.bias[phase::4].add_(bias[src::4], alpha=coeff)
    return head.eval().requires_grad_(False)


def apply_detail(view, delta):
    """Keep only supported luminance changes on the visible face.

    A pose correction can move edges. Suppress any residual that no longer
    agrees with the direction of local contrast on the final portrait.
    """
    if view.skin is None or view.hair is None:
        return view
    h, w = view.image.shape[:2]
    x = (h-w)//2
    if h < w or delta.shape != (h, h):
        return view
    residual = delta[:, x:x+w]
    pixels = view.image
    gray = cv.cvtColor(pixels, cv.COLOR_BGR2GRAY).astype(np.float32)
    edges = gray - cv.GaussianBlur(gray, (0, 0), 1.4)
    valid = np.clip((view.skin-.35)*2, 0, 1) * (1-view.hair)
    valid = np.minimum(valid, cv.GaussianBlur(cv.erode(valid, np.ones((5, 5), np.uint8)), (0, 0), 1.5))
    change = np.sign(edges)*np.minimum(np.abs(residual), np.minimum(.7*np.abs(edges), 10.))
    change = np.rint(change*valid*(residual*edges > 0))
    lo, hi = pixels.min(axis=2).astype(np.float32), pixels.max(axis=2).astype(np.float32)
    change = np.clip(change, -lo, 255-hi)
    return replace(view, image=(pixels + change[:, :, None]).astype(np.uint8))


def safe_detail(reader, ref, front, view, delta):
    """Back off on unstable contours, keeping the original pose and fit points."""
    from .weight_metrics import measure
    from tryon.face import Reject

    before = measure(reader, ref, front, view)
    required = ("jaw", "eye", "identity", "shape", "yaw")
    if any(before[k] is None for k in required):
        return view, 0.
    bounds = {"jaw": .0015, "eye": .012, "lid": .020, "shape": .004,
              "expression": .0025, "gaze": .025}
    best = view, 0.
    score = 0.
    for fraction in (1., .75, .5, .25):
        # Penalties below are nonnegative, so no remaining fraction can
        # beat this result. Ties keep the earlier, stronger correction.
        if score >= fraction:
            break
        proposal = apply_detail(view, delta*fraction)
        if proposal is view:
            break
        try:
            current = measure(reader, ref, front, proposal)
        except (Reject, cv.error):
            continue
        if any(current[k] is None for k in required):
            continue
        if (current["identity"] < max(.48, before["identity"]-.008)
                or abs(current["yaw"]-before["yaw"]) > 1.2):
            continue
        if any(before[k] is not None and
               (current[k] is None or abs(current[k]) > abs(before[k])+limit)
               for k, limit in bounds.items()):
            continue
        # Prefer more detail among stable candidates. Penalise any jaw or
        # eye drift so the strongest filter cannot win on contrast alone.
        quality = (fraction - max(0., current["jaw"]-before["jaw"])/.002
                   - max(0., current["eye"]-before["eye"])/.020)
        if quality > score:
            best, score = (proposal, fraction), quality
    return best


@contextmanager
def capture_detail(studio, head, *, adaptive=False):
    """Evaluate an extra RGB projection using the same decoder activations.

    For a single offline request. Keep the base pixels for all retry and
    geometry decisions. Both images and landmark arrays are retained only
    within the request to prevent object ID reuse across candidate poses.
    """
    from tryon import deep
    batches = local()
    turns, portraits = {}, {}
    render, display = studio._render, deep._display

    def project(module, inputs, output):
        new = torch.pixel_shuffle(head(inputs[0]), 2).sigmoid().float()
        old = torch.pixel_shuffle(output, 2).sigmoid().float()
        diff = (new-old)*255
        batches.delta = .299*diff[:, 0] + .587*diff[:, 1] + .114*diff[:, 2]

    def render_pair(*args, **kwargs):
        images = render(*args, **kwargs)
        for image, delta in zip(images, batches.delta, strict=True):
            # Most retry poses never reach the renderer. Leave their residuals
            # on the GPU instead of synchronizing and upscaling each of them.
            turns[id(image)] = image, delta
        del batches.delta
        return images

    def observe(vision, image, *args, **kwargs):
        view = display(vision, image, *args, **kwargs)
        entry = turns.pop(id(image), None)
        if entry is not None:
            portraits[id(view.points)] = view.points, entry[1], image.shape[:2]
        return view

    def enhance(reader, ref, front, view):
        entry = portraits.get(id(view.points))
        if entry is None:
            return view, 0.
        h, w = entry[2]  # Square decoder image, before the portrait crop.
        delta = cv.resize(entry[1].cpu().numpy(), (w, h), interpolation=cv.INTER_CUBIC)
        if adaptive:
            return safe_detail(reader, ref, front, view, delta)
        return apply_detail(view, delta), 1.

    with (studio.decode.conv_img[0].register_forward_hook(project),
          patch.object(studio, "_render", render_pair), patch.object(deep, "_display", observe)):
        yield enhance
