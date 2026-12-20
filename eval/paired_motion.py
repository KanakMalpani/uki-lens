"""Offline supervised fit of two native motion head controls from paired views."""
import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import BadZipFile

import cv2 as cv
import numpy as np
import torch
from torch.nn.functional import linear

from .compare_portrait import verified_root
from .paired_faces import detect
from .weight_trials import MOTION, export_motion, variant
from tryon.face import Reject, Vision, yaw
from tryon.studio import Studio


LIMIT = np.array([.06, .04])
SPLITS = ("train", "validation", "test")


def check(rows):
    if {r["split"] for r in rows} != set(SPLITS):
        raise ValueError("Need all three splits")
    seen, ids = {}, set()
    for r in rows:
        if r["id"] in ids or Path(r["id"]).name != r["id"]:
            raise ValueError("Bad pair id")
        ids.add(r["id"])
        for key in ("person", "front_hash", "side_hash"):
            if seen.setdefault(r[key], r["split"]) != r["split"]:
                raise ValueError("Split leakage")


def geometry(points, angle):
    """Visible contour and eye corners relative to bridge in face heights."""
    if points.shape != (478, 3) or not np.isfinite(points).all():
        raise Reject()
    p = points[:, :2].astype(float)
    axis = p[152] - p[10]
    height = np.linalg.norm(axis)
    if height < 50 or not np.isfinite(angle) or abs(angle) < 20:
        raise Reject()
    down = axis / height
    across = np.sign(angle) * np.array([down[1], -down[0]])
    jaw, eye = ([172, 150, 176], [33, 133]) if angle > 0 else ([397, 379, 400], [263, 362])
    # Average the two corners separately from the span to avoid fitting gaze.
    pos = (p - p[168]) @ np.stack([across, down], axis=1) / height
    return np.stack([pos[jaw].mean(axis=0).tolist() + [pos[152, 1]],
                     pos[eye].mean(axis=0).tolist() + [np.linalg.norm(pos[eye[1]] - pos[eye[0]])]])


def solve(samples):
    """Ridge in fractions of allowed head movement, with equal subject weight."""
    counts = Counter(person for person, _, _ in samples)
    if len(counts) < 3:
        raise ValueError("Too few valid train subjects")
    gram, cross = np.zeros((2, 2)), np.zeros(2)
    for person, jac, error in samples:
        # Different lighting, expression and pitch can swamp the signal.
        weight = np.minimum(1., .015 / np.maximum(abs(error), 1e-8)) / counts[person]
        gram += jac.T @ (weight[:, None] * jac)
        cross += jac.T @ (weight * error)
    scale = np.trace(gram) / 2
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("No usable motion response")
    coeff = np.linalg.solve(gram + np.eye(2) * scale * .5, cross)
    if not np.isfinite(coeff).all():
        raise ValueError("Non-finite motion fit")
    return LIMIT * coeff / max(1., abs(coeff).max())


def heads(state, device):
    return {name: tuple(state[f"detector.fc_{name}.{k}"].to(device) for k in ("weight", "bias"))
            for name in ("kp", "exp")}


def observe(studio, mesh, path, alternatives):
    with np.load(path, allow_pickle=False) as data:
        side, front = data["side_points"], data["front"]
    if front.shape != (640, 640, 3) or front.dtype != np.uint8 or side.shape != (478, 3):
        raise Reject()
    angle = yaw(side)
    target = geometry(side, angle)
    hidden = []
    with studio.motion.detector.fc_kp.register_forward_pre_hook(lambda m, args: hidden.append(args[0])):
        source = studio._encode(front)
    size, motion, pose, features = source

    def render(src, command):
        image = studio._render(src, [command], 80)[0]
        p = detect(mesh, image)
        measured = yaw(p)
        return geometry(p, measured), measured

    # The network command and observed landmark yaw have opposite signs.
    # Correct once on the original only, then freeze this camera for all edits.
    command = -angle
    base, observed = render(source, command)
    if abs(observed - angle) > 2:
        adjusted = float(np.clip(command + observed - angle, -72., 72.))
        try:
            other, measured = render(source, adjusted)
            if abs(measured - angle) < abs(observed - angle):
                command, base, observed = adjusted, other, measured
        except (Reject, cv.error):
            pass
    if abs(observed - angle) > 7:
        raise Reject()
    results = []
    for head in alternatives:
        # Only these linear projections change. Reuse the same encoded feature
        # volume, motion backbone and pose without mutating the base module.
        edited = {k: linear(hidden[0], *v) for k, v in head.items()}
        try:
            desc, actual = render((size, motion | edited, pose, features), command)
            if abs(actual - angle) > 7:
                raise Reject()
            results.append((desc, abs(actual - angle)))
        except (Reject, cv.error):
            results.append(None)
    return target, base, abs(observed - angle), results


def summarize(scores, total, baseline_count):
    result = dict(attempted=total, baseline_valid=baseline_count, matched=len(scores))
    if scores:
        for key, values in zip(("baseline", "candidate"), np.mean(scores, axis=0)):
            result[key] = dict(zip(("jaw_mae", "eye_mae", "yaw_mae_deg"), values.tolist()))
    return result


@torch.inference_mode()
def run(data, output, cpu=False):
    if output.exists():
        raise FileExistsError(output)
    rows = json.loads((data / "pairs.json").read_text())
    check(rows)
    root = verified_root()
    state = torch.load(root / MOTION, map_location="cpu", weights_only=True)
    studio = Studio(root, cpu=cpu)
    trials = [heads(variant(state, *step, depth=True), studio.device)
              for axis in np.diag(LIMIT) for step in (axis, -axis)]
    summary = {}
    with Vision._new_mesh() as mesh:
        for split in SPLITS:
            subset = [r for r in rows if r["split"] == split]
            samples, scores, valid = [], [], 0
            for row in subset:
                try:
                    target, base, yaw_error, turns = observe(
                        studio, mesh, data / (row["id"] + ".npz"), trials)
                except (cv.error, ValueError, KeyError, OSError, BadZipFile, EOFError):
                    continue
                valid += 1
                if any(t is None for t in turns):
                    continue
                if split == "train":
                    jac = np.column_stack([(turns[i][0] - turns[i+1][0]).ravel()/2 for i in (0, 2)])
                    samples.append((row["person"], jac, (target-base).ravel()))
                else:
                    scores.append([np.r_[np.abs(desc-target).mean(axis=1), err]
                                   for desc, err in [(base, yaw_error), turns[0]]])
            if split == "train":
                jaw, eye = solve(samples).tolist()
                restored = export_motion(state, output, jaw, eye, depth=True)
                trials = [heads(restored, studio.device)]
                summary[split] = dict(attempted=len(subset), baseline_valid=valid,
                                      fitted=len(samples), subjects=len({s[0] for s in samples}),
                                      jaw=jaw, eye_depth=eye)
            else:
                summary[split] = summarize(scores, len(subset), valid)
            print(split, summary[split], flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_folder", type=Path)
    parser.add_argument("output_folder", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    run(args.data_folder, args.output_folder, args.cpu)
