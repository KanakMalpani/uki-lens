"""Offline comparison to the previously shown direct paired checkpoint."""
import argparse
import copy
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import zipfile

import cv2 as cv
import numpy as np

from .native_compare import load_weights, observe
from .paired_clarity import enhance
from .paired_decoder import check_pairs
from .paired_expression import improve
from .paired_faces import SOURCES
from .portrait_variant import _digest
from .weight_metrics import measure
from .wide_pairs import ADDITIONAL
from .wide_restore import load, restore
from .studio_finish import photographic_preview, structure
from tryon.texture_recovery import recover
from tryon.assets import ROOT
from .weight_trials import StudyEngine
from tryon.face import Reject


def _geometry_passes(before, after):
    bounds = dict(jaw=.0025, eye=.016, lid=.022, shape=.004, gaze=.028, expression=.0012)
    for key in ("yaw","expression","eye","jaw"):
        if any(r.get(key) is None or not math.isfinite(r[key]) for r in (before,after)):
            return False
    if abs(after["yaw"]-before["yaw"]) > 1.3:
        return False
    return all(before.get(k) is None or (math.isfinite(before[k]) and after.get(k) is not None and
               math.isfinite(after[k]) and abs(after[k]) <= abs(before[k])+v)
               for k,v in bounds.items())


def passes(before, after):
    return (all(r.get("identity") is not None and math.isfinite(r["identity"])
                for r in (before, after))
            and after["identity"] >= max(.48, before["identity"]-.009)
            and _geometry_passes(before, after))


def refine_view(net, reader, ref, front, base, view, *, quality=False):
    """Keep existing fit points and compare the actual pixels after all edits."""
    before = measure(reader,ref,front,base)
    corrected = improve(reader,ref,front,base)
    # A lip correction moves image coordinates. Discard the projected residual
    # in this case and restore the corrected pixels directly.
    if corrected is not base:
        view = corrected
    restored = restore(net,view,amount=1.)
    strong = enhance(reader,ref,front,restored, strength=.55)

    def options():
        for scale in (1., .65, .35):
            yield scale, (strong.image if scale == 1. else
                          cv.addWeighted(strong.image,scale,corrected.image,1.-scale,0))
        # A global change may disturb mouth or eye landmarks. Try a localized
        # correction referenced to this person's front instead.
        local = enhance(reader,ref,front,corrected, strength=.5)
        if local is not corrected:
            yield .5, local.image
        if quality:
            recovered = recover(front,corrected)
            if recovered is not corrected:
                yield .5, recovered.image
        if corrected is not base:
            yield 0., corrected.image

    def worth_recognizing(metrics):
        return (_geometry_passes(before, metrics) and
                (corrected is base or metrics["expression"] <= before["expression"]-.003))

    for scale, image in options():
        candidate = replace(base,image=image)
        try:
            after = measure(reader,ref,front,candidate,identity_if=worth_recognizing)
            if not passes(before, after):
                continue
            # Check the landmarks used for frame projection as well as the
            # independently re-detected ones. Do not relax app acceptance.
            score = float(ref @ reader.feature(image,base.points))
            if math.isfinite(score) and score >= .48:
                selected = replace(candidate,identity=score)
                if quality:
                    selected = finish_side(reader, ref, front, selected, before, after,
                                           corrected=corrected is not base)
                return selected, scale
        except (Reject,cv.error):
            pass
    return base, 0.


def finish_side(reader, ref, front, selected, before, previous, *, corrected=False):
    """Protect the earlier result as well as the unretouched portrait."""
    def options():
        if not corrected:
            local = recover(front, selected)
            if local is not selected:
                yield local
        detailed = structure(selected)
        if detailed is not selected:
            for strength in ((.2,) if corrected else (.45,.2)):
                yield replace(selected, image=cv.addWeighted(
                    detailed.image, strength, selected.image, 1.-strength, 0))

    try:
        def stable(metrics):
            return (_geometry_passes(before, metrics) and _geometry_passes(previous, metrics)
                    and metrics["expression"] <= previous["expression"] + .0005
                    and (not corrected or metrics["expression"] <= before["expression"]-.003))

        for new in options():
            metrics = measure(reader, ref, front, new, identity_if=stable)
            if passes(before, metrics) and passes(previous, metrics):
                score = float(ref @ reader.feature(new.image,selected.points))
                if math.isfinite(score) and score >= max(.48, selected.identity-.009):
                    return replace(new, identity=score)
    except (Reject, cv.error):
        pass
    return selected


def from_split(work, split, pids):
    rows = json.loads((work/"data/pairs.json").read_text())
    check_pairs(rows)
    groups = {}
    for r in rows:
        if r["split"]==split:
            groups.setdefault(r["person"], r)
    sources = SOURCES | ADDITIONAL
    archives = {}
    try:
        for i,row in enumerate(groups.values()):
            key = row["source"]
            if key not in archives:
                folder = work if key in ADDITIONAL else work.parent/"paired"
                path = folder/(key+".zip")
                if _digest(path) != sources[key][3]:
                    raise ValueError("Bad evaluation archive")
                archives[key] = zipfile.ZipFile(path)
            z = archives[key]
            blob = z.read(z.infolist()[row["front"]])
            if sha256(blob).hexdigest() != row["front_hash"]:
                raise ValueError("Wrong front photo")
            yield pids[i % len(pids)],blob,row["id"]
    finally:
        for z in archives.values():
            z.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--split",choices=("examples","test","validation"),default="examples")
    parser.add_argument("--example",nargs=2,action="append")
    parser.add_argument("--direct",action="store_true",help="Use the new projection during pose selection too")
    parser.add_argument("--quality", action="store_true",
                        help="Compare the last wide model to the photographic recovery candidate")
    parser.add_argument("--candidate-only", action="store_true", help="Run just the new variant")
    parser.add_argument("--cases", type=int, nargs="+", help="Subset for diagnostics")
    args = parser.parse_args()
    if args.direct and args.quality:
        parser.error("Use the same pose decoder for the quality comparison")
    if bool(args.example) != (args.split=="examples"):
        parser.error("Pass --example PID FILE for the examples split only")
    previous = args.work.parent/"paired"/"decoder"/"checkpoint"
    old = load_weights(previous)[1]
    fresh = load_weights(args.work/"decoder"/"checkpoint")[1]
    root = ROOT.parent/"datasets/tryon"
    engine = StudyEngine(root,[ROOT/"catalog/frame_sizes.csv", root.parent/"frame_sizes.csv",
                           root/"AI_Tryon_Synthetic_Data/frame_sizes.csv"],economy=True)
    engine.deep_preview = engine.temple_preview = True
    engine.profile_quality = engine.recover_profiles = False
    engine.warmup()
    studio = engine.vision.studio
    net = load(args.work/"restore",studio.device)
    projection = copy.deepcopy(studio.decode.conv_img[0])
    projection.load_state_dict({k.removeprefix("conv_img.0."):v for k,v in fresh.items()
                                if k.startswith("conv_img.0.")},strict=True)
    projection.eval().requires_grad_(False)

    def refine(*inputs):
        return refine_view(net,*inputs,quality=engine.recover_profiles)

    cases = ((pid,Path(photo).read_bytes(),str(i)) for i,(pid,photo) in enumerate(args.example or []))
    if not args.example:
        cases = from_split(args.work,args.split,sorted(engine.frames)[:4])
    args.output.mkdir(exist_ok=False)
    for v in (0,1):
        (args.output/f"v{v}").mkdir()
    outputs = []
    for i,(pid,blob,case) in enumerate(cases):
        if args.cases and i not in args.cases:
            continue
        engine.product(engine.frames[pid])
        first = (i+i//4)%2
        for v in ((1,) if args.candidate_only else (first,1-first)):
            engine.recover_profiles = bool(v and args.quality)
            studio.decode.load_state_dict(fresh if v and args.direct else old,strict=True)
            use_detail = bool(v or args.quality)
            with photographic_preview() if engine.recover_profiles else nullcontext():
                result = observe(engine,pid,blob,args.output/f"v{v}"/str(i),
                                 projection=projection if use_detail and not args.direct else None,
                                 refine=refine if use_detail else None)
            outputs.append(dict(result,case=i,source=case,variant=v,split=args.split,direct=args.direct,
                                quality=engine.recover_profiles))
        print(i,[(r["variant"],r["complete"],round(r["wall_seconds"],2),
                  [v.get("fraction") for v in r["views"]]) for r in outputs[-2:] if r["case"]==i],flush=True)
        (args.output/"scores.json").write_text(json.dumps(outputs,allow_nan=False,indent=2))


if __name__=="__main__":
    main()
