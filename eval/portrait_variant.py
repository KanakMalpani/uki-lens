"""Build an isolated, data-free portrait calibration for local A/B evaluation.

Run python -m eval.portrait_variant. All four model files stay in ignored
storage. Load only the tensor state into the verified base architecture.
Compare with python -m eval.compare_portrait front.jpg [--detail].
"""
import argparse
import hashlib
import json
import shutil

import torch

from tryon.assets import ASSETS, LIVE, ROOT, ensure_assets


VARIANT = LIVE.parent / "eye-depth-v1"
MOTION = "motion_extractor.pth"
SHARE = .05
DECODER = "spade_generator.pth"
DETAIL_VARIANT = LIVE.parent / "phase-detail-v1"
DETAIL_GAIN = 1.05


def calibrate(state):
    """Transfer depth between the rotating and non-rotating eye controls.

    For source pose R=I the two linear heads enter the model as kp+exp.
    Keeping that sum fixed gives a change proportional to (I-R) on turns.
    The two eye indices match the existing gaze controls in Studio._render.
    """
    variant = dict(state)
    for name, shape in (("weight", (63,768)), ("bias", (63,))):
        k, e = "detector.fc_kp."+name, "detector.fc_exp."+name
        if tuple(state[k].shape) != shape or tuple(state[e].shape) != shape:
            raise ValueError("Unexpected LivePortrait motion head")
        variant[k], variant[e] = state[k].clone(), state[e].clone()
        for i in (11, 15):
            row = 3*i + 2
            delta = SHARE * state[k][row]
            variant[k][row] -= delta
            variant[e][row] += delta
    return variant


def calibrate_detail(state):
    """Increase phase contrast while retaining each channel's mean logit.

    The decoder ends in RGB × four subpixels, then a 2x shuffle and sigmoid.
    Preserve the average over phases for every filter and bias independently.
    This is a detail experiment and cannot recover hidden facial geometry.
    """
    variant = dict(state)
    for suffix, shape in (("weight", (12,64,3,3)), ("bias", (12,))):
        name = "conv_img.0."+suffix
        if tuple(state[name].shape) != shape:
            raise ValueError("Unexpected LivePortrait RGB output head")
        phases = state[name].reshape(3,4,*shape[1:])
        mean = phases.mean(dim=1, keepdim=True)
        variant[name] = (mean + (phases-mean)*DETAIL_GAIN).reshape(shape)
    return variant


def _spec(detail):
    if detail:
        return (DETAIL_VARIANT, DECODER, calibrate_detail, DETAIL_GAIN,
                "Subpixel residual gain on output logits, no training data")
    return (VARIANT, MOTION, calibrate, SHARE,
            "Eye depth transfer between kp and exp, no training data")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(*, detail=False):
    root = ensure_assets()
    folder, changed, transform, strength, method = _spec(detail)
    folder.mkdir(exist_ok=False)
    shutil.copy2(ROOT / "LICENSE-LivePortrait.txt", folder)
    files = {}
    for name, (_, expected) in ASSETS.items():
        if not name.endswith(".pth"):
            continue
        source, dest = root/name, folder/name
        if _digest(source) != expected:
            raise ValueError("Unverified base weight")
        if name == changed:
            state = torch.load(source, map_location="cpu", weights_only=True)
            torch.save(transform(state), dest)
        else:
            shutil.copy2(source, dest)
        files[name] = dict(base=expected, variant=_digest(dest))
    meta = dict(variant=folder.name, weights=files, method=method)
    meta["gain" if detail else "share"] = strength
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return folder


def load_candidate(studio, *, detail=False):
    """Require exact agreement with the data-free transformation of pinned weights."""
    folder, changed, transform, _, _ = _spec(detail)
    original = LIVE / changed
    if _digest(original) != ASSETS[changed][1]:
        raise ValueError("Unverified source model")
    target = transform(torch.load(original, map_location="cpu", weights_only=True))
    candidate = torch.load(folder / changed, map_location="cpu", weights_only=True)
    if candidate.keys() != target.keys() or any(
            not isinstance(v, torch.Tensor) or v.dtype != target[k].dtype or
            not torch.equal(v, target[k]) for k, v in candidate.items()):
        raise ValueError("Unexpected candidate model")
    model = studio.decode if detail else studio.motion
    model.load_state_dict(candidate, strict=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail",action="store_true",help="Edit the decoder instead of the motion head")
    print(build(detail=parser.parse_args().detail))
