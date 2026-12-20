"""Local, offline comparisons of the full 60-degree try-on with motion edits.

Run in its own process, for example
python -m eval.weight_trials --case PID photo.jpg --variant 0.03 -0.01 --out data/tmp/run1

Every trial uses the verified base for its starting weights. The baseline is
always run. The output folder must be new and should stay outside version control.
"""
import argparse
import base64
import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import torch

from . import eye_variant, jaw_variant
from .compare_portrait import verified_root
from .detail_head import capture_detail, detail_head
from .portrait_variant import MOTION, _digest
from .weight_metrics import measure, texture
from tryon import deep
from tryon.assets import ASSETS, ROOT
from tryon.engine import Engine
from tryon.face import Reject


class StudyEngine(Engine):
    """Historical one-input trials are only run by the offline comparison tools."""
    deep_turn = Engine._profile_run


def variant(state, jaw, eye, *, depth=False):
    """Apply independent row edits without accumulating changes between trials."""
    if jaw:
        state = jaw_variant.calibrate(state, jaw)
    if eye:
        edit = eye_variant.calibrate_depth if depth else eye_variant.calibrate
        state = edit(state, eye)
    return state


def export_motion(state, folder, jaw, eye, *, depth=False):
    """Save only the edited module and verify an exact round trip."""
    folder.mkdir(parents=True, exist_ok=False)
    changed = variant(state, jaw, eye, depth=depth)
    path = folder / MOTION
    torch.save(changed, path)
    restored = torch.load(path, map_location="cpu", weights_only=True)
    if restored.keys() != changed.keys() or any(
            v.dtype != restored[k].dtype or not torch.equal(v, restored[k])
            for k, v in changed.items()):
        raise ValueError("The saved motion head failed validation.")
    shutil.copy2(ROOT / "LICENSE-LivePortrait.txt", folder)
    manifest = dict(base_sha256=ASSETS[MOTION][1], variant_sha256=_digest(path),
                    jaw=jaw, eye=eye, eye_axis="depth" if depth else "span", module=MOTION)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return restored


def render_case(engine, pid, blob, folder, *, detail=None, adaptive=False, refine=None):
    """Observe only successful projections. Measure the selected pixels after timing."""
    folder.mkdir()
    selected = {}
    project = deep._project

    def capture(reader, ref, view, asset, measurement, front, *args, **kwargs):
        fraction = 0.
        base = view
        if refine and kwargs.get("supplied") and getattr(engine,"recover_profiles",False) is True:
            from .studio_finish import front_finish
            view = front_finish(reader, ref, view)
        if enhance and not kwargs.get("supplied"):
            view, fraction = enhance(reader, ref, front, view)
        if refine and not kwargs.get("supplied"):
            try:
                view, fraction = refine(reader, ref, front, base, view)
            except (Reject, cv.error):
                view, fraction = base, 0.
        try:
            result = project(reader, ref, view, asset, measurement, front, *args, **kwargs)
        except (Reject, cv.error):
            if not (adaptive or refine) or view is base:
                raise
            # The optional texture pass must never cost a verified turn.
            view, fraction = base, 0.
            result = project(reader, ref, view, asset, measurement, front, *args, **kwargs)
        slot = 0 if kwargs.get("supplied") else (1 if view.angle < 0 else 2)
        selected[slot] = ref, front, view, fraction
        return result

    # Isolated CLI only. No hooks or modified weights in the serving process.
    context = (capture_detail(engine.vision.studio, detail, adaptive=adaptive)
               if detail is not None else nullcontext())
    with context as enhance, patch.object(deep, "_project", capture):
        result = engine.deep_turn(blob, pid, 60, complete=True)
    record = dict(pid=pid, complete=result["complete"], seconds=result["seconds"],
                  loaded_paise=result["loaded_paise"], views=[])
    for i, output in enumerate([result["front"], *result["views"]]):
        if not output.get("image"):
            record["views"].append({"rejected": output.get("warning")})
            continue
        ref, front, view, fraction = selected[i]
        (folder / f"{i}.jpg").write_bytes(base64.b64decode(output["image"]))
        if not cv.imwrite(str(folder / f"{i}-bare.png"), view.image):
            raise OSError("Could not write a comparison portrait.")
        if i:
            try:
                metrics = measure(engine.vision, ref, front, view)
                metrics.update(texture(engine.vision, view))
            except (Reject, cv.error):
                metrics = {"unmeasurable": True}
            record["views"].append(dict(metrics, fitted_yaw=output["yaw"], fraction=fraction))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=2, action="append", required=True, metavar=("PID", "PHOTO"))
    parser.add_argument("--variant", nargs=2, action="append", type=float,
                        metavar=("JAW", "EYE"), default=[])
    parser.add_argument("--data", type=Path, default=ROOT.parent / "datasets" / "tryon")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--export", action="store_true", help="Save and reload the single candidate")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--depth", action="store_true", help="Adjust common eye depth instead of spacing")
    parser.add_argument("--detail", type=float, action="append",
                        help="Test each specified decoder gain with each motion variant")
    parser.add_argument("--lock-pose", action="store_true",
                        help="Let the original decoder select the pose before applying detail")
    parser.add_argument("--adaptive", action="store_true", help="Check four detail levels on the selected pose")
    args = parser.parse_args()
    if args.adaptive and not args.lock_pose:
        parser.error("--adaptive requires --lock-pose")
    poses = args.variant or [(0., 0.)]
    trials = list(dict.fromkeys([(0., 0., 0.)] + [(j, e, g) for j, e in poses
                                                  for g in (args.detail or [0.])]))
    if args.export and len(trials) != 2:
        parser.error("Select one edited model for export.")
    source = verified_root() / MOTION
    args.out.mkdir(parents=True, exist_ok=False)
    weights = torch.load(source, map_location="cpu", weights_only=True)
    root = args.data
    engine = StudyEngine(root, [ROOT / "catalog/frame_sizes.csv", root.parent / "frame_sizes.csv",
                           root / "AI_Tryon_Synthetic_Data/frame_sizes.csv"],
                    economy=True, cpu=args.cpu)
    engine.deep_preview = engine.temple_preview = True
    engine.profile_quality = engine.recover_profiles = False
    engine.warmup()
    rows = []
    decoder = engine.vision.studio.decode
    original = decoder.conv_img[0]
    for number, (jaw, eye, gain) in enumerate(trials):
        head = detail_head(original, gain)
        if args.export and number:
            state = export_motion(weights, args.out / "checkpoint", jaw, eye, depth=args.depth)
            if gain:
                folder = args.out / "checkpoint"
                path = folder / "detail_head.pth"
                torch.save(head.state_dict(), path)
                head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
                manifest = folder / "manifest.json"
                meta = json.loads(manifest.read_text(encoding="utf8"))
                meta.update(detail_gain=gain, lock_pose=args.lock_pose, adaptive=args.adaptive,
                            detail_sha256=_digest(path),
                            decoder_base_sha256=ASSETS["spade_generator.pth"][1])
                manifest.write_text(json.dumps(meta, indent=2), encoding="utf8")
        else:
            state = variant(weights, jaw, eye, depth=args.depth)
        decoder.conv_img[0] = original if args.lock_pose else head
        engine.vision.studio.motion.load_state_dict(state, strict=True)
        folder = args.out / f"v{number}"
        folder.mkdir()
        for index, (pid, photo) in enumerate(args.case):
            try:
                record = render_case(engine, pid, Path(photo).read_bytes(), folder / str(index),
                                     detail=head if args.lock_pose and gain else None, adaptive=args.adaptive)
            except Reject as exc:
                record = dict(pid=pid, complete=False, rejected=exc.code)
            rows.append(dict(record, variant=number, jaw_step=jaw, eye_step=eye, detail=gain,
                             lock_pose=args.lock_pose, adaptive=args.adaptive,
                             eye_axis="depth" if args.depth else "span", case=index))
            (args.out / "scores.json").write_text(json.dumps(rows, allow_nan=False, indent=2),
                                                  encoding="utf8")
            print(number, jaw, eye, gain, index, pid, record["complete"], record.get("seconds"), flush=True)
    if _digest(source) != ASSETS[MOTION][1]:
        raise ValueError("Original checkpoint changed during evaluation.")


if __name__ == "__main__":
    main()
