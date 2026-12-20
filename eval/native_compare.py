"""Compare pinned and trained native weights in an offline try-on process."""
import argparse
import copy
from contextlib import nullcontext
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import zipfile
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from .compare_portrait import verified_root
from .kaggle_faces import ARCHIVE
from .native_decoder import KERNEL, check_groups
from .portrait_variant import DECODER, MOTION, _digest
from .weight_trials import render_case, variant as motion_variant
from tryon import deep
from tryon.assets import ASSETS, ROOT
from .weight_trials import StudyEngine
from tryon.engine import price
from tryon.face import Reject


def validate_state(original, candidate):
    if candidate.keys() != original.keys():
        raise ValueError("Checkpoint keys changed")
    for key, weight in original.items():
        updated = candidate[key]
        if (not isinstance(updated, torch.Tensor) or weight.shape != updated.shape
                or weight.dtype != updated.dtype):
            raise ValueError("Incompatible native layer")
        if key != KERNEL and not torch.equal(weight, updated):
            raise ValueError("Unexpected weight change")
    delta = candidate[KERNEL] - original[KERNEL]
    if not torch.isfinite(delta).all() or not delta.any():
        raise ValueError("Invalid or empty update")
    # Check DC and RGB conservation on the actual reloaded tensors.
    y, x = torch.meshgrid(torch.arange(-1., 2.), torch.arange(-1., 2.), indexing="ij")
    if (any((delta * plane).sum((-1, -2)).abs().max() > 1.e-5 for plane in (1, x, y)) or
            (delta.reshape(3, 4, *delta.shape[1:]) - delta[:4]).abs().max() > 1.e-6):
        raise ValueError("Unsafe colour or spatial change")


def load_weights(folder):
    original = torch.load(verified_root() / DECODER, map_location="cpu", weights_only=True)
    info = json.loads((folder / "manifest.json").read_text())
    if (info["base_sha256"] != ASSETS[DECODER][1]
            or info["tuned_sha256"] != _digest(folder / DECODER)):
        raise ValueError("Checkpoint hash mismatch")
    changed = torch.load(folder / DECODER, map_location="cpu", weights_only=True)
    validate_state(original, changed)
    return original, changed


def load_motion(folder):
    """Only allow a verified re-creation of the bounded paired motion edit."""
    from .paired_motion import LIMIT
    info = json.loads((folder / "manifest.json").read_text())
    if (info["base_sha256"] != ASSETS[MOTION][1] or info["module"] != MOTION
            or info["eye_axis"] != "depth" or _digest(folder/MOTION) != info["variant_sha256"]
            or not np.all(np.abs([info["jaw"], info["eye"]]) <= LIMIT)):
        raise ValueError("Invalid motion manifest")
    original = torch.load(verified_root()/MOTION, map_location="cpu", weights_only=True)
    modified = torch.load(folder/MOTION, map_location="cpu", weights_only=True)
    expected = motion_variant(original, info["jaw"], info["eye"], depth=True)
    if expected.keys() != modified.keys() or any(
            not torch.equal(v,modified[k]) or v.dtype != modified[k].dtype for k,v in expected.items()):
        raise ValueError("Unexpected motion edit")
    return original, modified


def source_metrics(image, generated, support):
    """Compare registered source and output only when target pose equals input."""
    size = (512, 512)
    mask = cv.resize(support, size, interpolation=cv.INTER_LINEAR)
    mask /= mask.sum()
    ref = cv.resize(image, size, interpolation=cv.INTER_AREA)
    y, z = (cv.cvtColor(x, cv.COLOR_BGR2GRAY).astype(np.float32) for x in (ref, generated))
    error = z-y
    fine_ref = y-cv.GaussianBlur(y, (0, 0), 1.5)
    fine_pred = z-cv.GaussianBlur(z, (0, 0), 1.5)
    def avg(x):
        return float((mask*x).sum())
    return dict(mae=avg(abs(error)), rmse=avg(error*error)**.5, bias=avg(error),
                fine_rmse=avg((fine_pred-fine_ref)**2)**.5,
                fine_mae=avg(abs(fine_pred-fine_ref)),
                detail_ratio=(avg(fine_pred**2)/max(1.e-6, avg(fine_ref**2)))**.5)


@torch.inference_mode()
def same_pose(studio, data):
    source = studio._encode(data["image"])
    outputs = []
    with studio.decode.register_forward_hook(lambda m, args, out: outputs.append(out.detach())):
        studio._render(source, [source[2][1]], 80)
    rgb = outputs[0].float().clamp(0, 1)
    pixels = (rgb[0].permute(1, 2, 0)*255).round().byte().cpu().numpy()
    return source_metrics(data["image"], pixels[:, :, ::-1], data["support"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("test", "validation", "examples"), required=True)
    parser.add_argument("--example", nargs=2, action="append", metavar=("PID", "PHOTO"))
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--motion", type=Path, help="Paired motion checkpoint directory")
    parser.add_argument("--previous", type=Path, help="Compare against an earlier pose-locked projection")
    parser.add_argument("--lock-pose", action="store_true",
                        help="Use the trained layer for detail only, leaving pose selection on the base.")
    args = parser.parse_args()
    if bool(args.example) != (args.split == "examples"):
        parser.error("--example is required only for the examples split")
    if args.previous and not args.lock_pose:
        parser.error("--previous requires --lock-pose")
    source = args.workspace / "kaggle-actors-v6.zip"
    inputs = args.workspace / "faces"
    rows = []
    if not args.example:
        rows = json.loads((inputs / "split.json").read_text())
        check_groups(rows)
        if _digest(source) != ARCHIVE:
            raise ValueError("Kaggle archive changed")
    weights = load_weights(args.checkpoint)
    motion = load_motion(args.motion) if args.motion else None
    args.output.mkdir(parents=True, exist_ok=False)
    root = ROOT.parent / "datasets/tryon"
    engine = StudyEngine(root, [ROOT / "catalog/frame_sizes.csv", root.parent / "frame_sizes.csv",
                           root / "AI_Tryon_Synthetic_Data/frame_sizes.csv"], economy=True, cpu=args.cpu)
    engine.deep_preview = engine.temple_preview = True
    engine.profile_quality = engine.recover_profiles = False
    engine.warmup()
    studio = engine.vision.studio
    projections = [None, None]
    if args.lock_pose:
        def make_projection(state):
            head = copy.deepcopy(studio.decode.conv_img[0])
            head.load_state_dict({k.removeprefix("conv_img.0."): v for k,v in state.items()
                                  if k.startswith("conv_img.0.")}, strict=True)
            return head.eval().requires_grad_(False)
        projections[1] = make_projection(weights[1])
        if args.previous:
            projections[0] = make_projection(load_weights(args.previous)[1])
    active = [r for r in rows if r["split"] == args.split]
    outputs = []
    for v in (0, 1):
        (args.output / f"v{v}").mkdir()
    with (nullcontext() if args.example else zipfile.ZipFile(source)) as archive:
        for i, row in enumerate(args.example or active):
            if args.example:
                pid, photo = row
                blob = Path(photo).read_bytes()
            else:
                pid = sorted(engine.frames)[i % min(4, len(engine.frames))]
                blob = archive.read(archive.infolist()[row["index"]])
                if sha256(blob).hexdigest() != row["digest"]:
                    raise ValueError("Wrong photo")
            # Warm products before both runs. Alternate order within each PID.
            engine.product(engine.frames[pid])
            first = (i // 4 + i % 4) % 2
            for variant in (first, 1 - first):
                if motion:
                    studio.motion.load_state_dict(motion[variant], strict=True)
                studio.decode.load_state_dict(weights[0 if args.lock_pose else variant], strict=True)
                result = observe(engine, pid, blob, args.output / f"v{variant}" / str(i),
                                 projection=projections[variant])
                if not args.example and not args.lock_pose:
                    with np.load(inputs / (row["id"] + ".npz"), allow_pickle=False) as data:
                        result["reconstruction"] = same_pose(studio, data)
                outputs.append(dict(result, case=i, variant=variant, split=args.split,
                                    lock_pose=args.lock_pose, motion_edit=bool(motion and variant),
                                    previous=bool(args.previous and not variant)))
            print(i, {r["variant"]: r["complete"] for r in outputs[-2:]}, flush=True)
            (args.output / "scores.json").write_text(json.dumps(outputs, allow_nan=False, indent=2),
                                                     encoding="utf8")


def observe(engine, pid, blob, folder, *, projection=None, refine=None):
    """Keep rejected attempts visible without modifying production checks."""
    inspect = deep.inspect
    attempts = []
    turn = engine.deep_turn
    timing = {}

    def timed(*args, **kwargs):
        start = perf_counter()
        try:
            return turn(*args, **kwargs)
        finally:
            timing["seconds"] = perf_counter() - start

    def record(vision, ref, view, output, measurement):
        metrics, issues = inspect(vision, ref, view, output, measurement)
        attempts.append(dict(yaw=float(view.angle), issues=list(issues),
                             before=metrics["portrait_cosine"], after=metrics["final_cosine"]))
        return metrics, issues

    with patch.object(deep, "inspect", record), patch.object(engine, "deep_turn", timed):
        try:
            result = render_case(engine, pid, blob, folder, detail=projection,
                                 adaptive=projection is not None and refine is None, refine=refine)
        except Reject as exc:
            result = dict(pid=pid, complete=False, rejected=exc.code, message=str(exc), views=[{}, {}])
    seconds = timing["seconds"]
    return dict(result, inspection_attempts=attempts, wall_seconds=seconds,
                wall_paise=price(seconds, engine.hourly) / .60)


if __name__ == "__main__":
    main()
