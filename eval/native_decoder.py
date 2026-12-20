"""Fit the original RGB projection on local, subject-disjoint reconstructions.

This is an offline fit of the final decoder weights, with no change to
the inference graph. The original weights remain available for comparison.
"""
import argparse
import json
from pathlib import Path
import shutil

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

from .compare_portrait import verified_root
from .kaggle_faces import ARCHIVE, DATASET
from .portrait_variant import DECODER, _digest
from tryon.assets import ASSETS, ROOT
from tryon.studio import Studio


KERNEL = "conv_img.0.weight"
SEED = 127


def check_groups(rows):
    if not rows or {r["split"] for r in rows} != {"train", "validation", "test"}:
        raise ValueError("Expected three nonempty partitions")
    owners, images = {}, set()
    for r in rows:
        if owners.setdefault(r["person"], r["split"]) != r["split"]:
            raise ValueError("Subject shared across partitions")
        if r["digest"] in images:
            raise ValueError("Duplicate image")
        images.add(r["digest"])


def spatial_basis():
    # A correction in this six-dimensional subspace is zero on constant
    # and linearly varying features. Preserve each filter's sum and tilt.
    y, x = torch.meshgrid(torch.arange(-1., 2.), torch.arange(-1., 2.), indexing="ij")
    affine = torch.stack((torch.ones_like(x), x, y)).reshape(3, 9).double()
    return torch.linalg.qr(affine.T, mode="complete").Q[:, 3:]


def solve(gram, cross, regularization=.12):
    """Ridge fit four subpixel corrections, sharing them across RGB logits."""
    scale = gram.diagonal().mean()
    if not torch.isfinite(scale) or scale <= 0 or regularization <= 0:
        raise ValueError("Degenerate training features")
    system = gram + torch.eye(len(gram), dtype=gram.dtype) * (regularization * scale)
    coeff = torch.linalg.solve(system, cross)
    dy = coeff.T.reshape(4, -1, 6) @ spatial_basis().T
    return dy.reshape(4, -1, 3, 3).repeat(3, 1, 1, 1).float()


def edited(base, delta, strength):
    if (not 0 <= strength <= 1 or delta.shape != base.shape or
            not torch.isfinite(delta).all() or base.shape != (12, 64, 3, 3)):
        raise ValueError("Invalid decoder edit")
    return base + strength * delta


@torch.inference_mode()
def reconstruction(studio, image, target=None):
    """Capture the decoder input and logits at the source or a specified pose."""
    source = studio._encode(image)
    x, y = [], []
    def capture(module, inputs, output):
        x.append(inputs[0].detach())
        y.append(output.detach())
    with studio.decode.conv_img[0].register_forward_hook(capture):
        studio._render(source, [source[2][1] if target is None else target], 80)
    return x[0], y[0].float()


@torch.inference_mode()
def samples(studio, data, rng, texture_prior=0.):
    image, support = data["image"], data["support"]
    features, logits = reconstruction(studio, image)
    return projection_samples(features, logits, support, rng, image=image, texture_prior=texture_prior)


@torch.inference_mode()
def projection_samples(features, logits, support, rng, *, image=None, texture_prior=0., gain_map=None):
    """Regress a registered pixel target or the paired regional contrast target."""
    if (image is None) == (gain_map is None):
        raise ValueError("Specify exactly one target")
    device = features.device
    h, w = features.shape[-2:]
    if (h, w) != support.shape or features.shape[1] != 64:
        raise ValueError("Unexpected final decoder geometry")
    # Select observed face pixels, oversampling eye and jaw regions. The
    # source is a training target only at the same pose, never at false yaw.
    probabilities = support.ravel().astype(np.float64)
    indices = rng.choice(h*w, size=4096, p=probabilities/probabilities.sum())
    iy, ix = torch.from_numpy(indices).to(device).div(w, rounding_mode="floor"), torch.from_numpy(indices%w).to(device)
    tiles = F.pad(features, (1, 1, 1, 1))[0].unfold(1, 3, 1).unfold(2, 3, 1)
    patches = tiles[:, iy, ix].permute(1, 0, 2, 3).reshape(-1, 64, 9).float()
    design = (patches @ spatial_basis().to(device=device, dtype=torch.float32)).flatten(1)
    pred = F.pixel_shuffle(logits, 2).sigmoid()
    luma = pred.new_tensor([.299, .587, .114])[None, :, None, None]
    # Fit the observed fine structure. Suppress large mismatched edges
    # and avoid fitting lighting, skin tone and absolute colour offsets.
    def highpass(x):
        return x - F.avg_pool2d(x, 5, stride=1, padding=2, count_include_pad=False)
    if image is not None:
        rgb = cv.cvtColor(cv.resize(image, (2*w, 2*h), interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB)
        target = torch.from_numpy(rgb).to(device).permute(2, 0, 1).float()[None]/255.
        fine = highpass(((target-pred)*luma).sum(dim=1, keepdim=True))
        if texture_prior:
            fine += texture_prior * highpass((pred*luma).sum(1, keepdim=True))
    else:
        if gain_map.shape != (2*h, 2*w) or not np.isfinite(gain_map).all():
            raise ValueError("Invalid regional target")
        gain = torch.as_tensor(gain_map, device=device, dtype=pred.dtype)
        fine = gain * highpass((pred*luma).sum(1, keepdim=True))
    derivative = (pred*(1-pred)*luma).sum(dim=1, keepdim=True).clamp_min(.06)
    residual = (fine/derivative).clamp(-.30, .30)
    response = F.pixel_unshuffle(residual, 2)[0, :, iy, ix].T
    return (design.T @ design).cpu().double(), (design.T @ response).cpu().double()


def fit(studio, inputs, rows, texture_prior=0.):
    check_groups(rows)
    rng = np.random.default_rng(SEED)
    gram = torch.zeros(384, 384, dtype=torch.float64)
    cross = torch.zeros(384, 4, dtype=torch.float64)
    n = 0
    for row in rows:
        if row["split"] != "train":
            continue
        with np.load(inputs / (row["id"] + ".npz"), allow_pickle=False) as data:
            g, c = samples(studio, data, rng, texture_prior)
        gram += g
        cross += c
        n += 1
        if n % 32 == 0:
            print("training images", n, flush=True)
    return solve(gram, cross)


def save_checkpoint(folder, delta, strength, rows, texture_prior=0., *, provenance=None):
    check_groups(rows)
    source = verified_root() / DECODER
    state = torch.load(source, map_location="cpu", weights_only=True)
    original = state[KERNEL]
    state[KERNEL] = edited(original, delta, strength)
    if torch.equal(original, state[KERNEL]):
        raise ValueError("No weights changed")
    folder.mkdir(parents=True, exist_ok=False)
    checkpoint = folder / DECODER
    torch.save(state, checkpoint)
    restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.keys() != restored.keys() or any(not torch.equal(v, restored[k]) for k,v in state.items()):
        raise ValueError("Weight reload failed")
    shutil.copy2(ROOT / "LICENSE-LivePortrait.txt", folder)
    info = dict(dataset=DATASET, version=6, archive_sha256=ARCHIVE,
                base_sha256=ASSETS[DECODER][1], tuned_sha256=_digest(checkpoint),
                changed_key=KERNEL, changed_values=int((original != state[KERNEL]).sum()),
                strength=strength, seed=SEED, texture_prior=texture_prior,
                training_photos=sum(r["split"]=="train" for r in rows),
                training_subjects=len({r["person"] for r in rows if r["split"]=="train"}))
    if provenance is not None:
        for key in ("dataset", "version", "archive_sha256", "texture_prior"):
            info.pop(key)
        info["paired_training"] = provenance
    (folder / "manifest.json").write_text(json.dumps(info, indent=2))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--texture-prior", type=float, default=0.)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.texture_prior <= .3:
        parser.error("texture prior must be between 0 and 0.3")
    rows = json.loads((args.inputs / "split.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    studio = Studio(verified_root(), cpu=args.cpu)
    delta = fit(studio, args.inputs, rows, args.texture_prior)
    torch.save(delta, args.output / "delta.pth")
    print("delta/base norm", float(delta.norm()/studio.decode.conv_img[0].weight.detach().cpu().norm()))
    print(save_checkpoint(args.output / "full", delta, 1., rows, args.texture_prior))


if __name__ == "__main__":
    main()
