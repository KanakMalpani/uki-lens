"""Compare saved local portrait edits on the two first-pass 60 degree turns.

Run python -m eval.compare_portrait front.jpg [other.jpg ...] [--detail].
CPU only. Prints JSON without photos, filenames, landmarks or embeddings.
Model diagnostics only, before retry selection, refinement or frame fitting.
"""
import argparse
from copy import copy, deepcopy
import json
from pathlib import Path

import cv2 as cv

from .portrait_variant import _digest, _spec, load_candidate
from tryon.assets import ASSETS, EXTRA_ASSETS, LIVE
from tryon.deep import _display, _fit_reference
from tryon.face import Reject, Vision, read_photo, yaw
from tryon.jaw import _LEFT, _RIGHT, _profile, jaw_error
from tryon.profile_likeness import eye_detail_error, shape_error


def verified_root():
    """Check every file Vision will load without downloading or repairing files."""
    expected = {LIVE / k: v for k, v in ASSETS.items()}
    for path, (_, digest) in (expected | EXTRA_ASSETS).items():
        if _digest(path) != digest:
            raise ValueError(f"Unverified local asset: {path.name}")
    return LIVE


def candidate_studio(base, *, detail=False):
    """Share frozen, unedited modules. Keep the edited module independent."""
    candidate = copy(base)
    key = "decode" if detail else "motion"
    setattr(candidate, key, deepcopy(getattr(base, key)))
    load_candidate(candidate, detail=detail)
    return candidate


def metrics(front, view, command):
    # jaw_error returns zero for both an exact match and a missing measurement.
    side = _RIGHT if view.angle > 0 else _LEFT
    supported = all(_profile(p.points, side) is not None for p in (front, view))
    magnitude = -float(view.angle) if command > 0 else float(view.angle)
    return dict(yaw=float(view.angle), identity=view.identity,
                pose_ok=43 <= magnitude <= 76 and abs(magnitude - abs(command)) <= 13,
                jaw_error=jaw_error(front, view) if supported else None,
                shape_error=shape_error(front, view), eye_error=eye_detail_error(front, view))


def compare(vision, candidate, photo):
    base, points, ref, light, masks = vision.prepare(
        read_photo(photo), allow_turn=True, return_masks=True, turn_degrees=None)
    if not abs(yaw(points)) <= 15:
        raise Reject(code="align_front")
    front = _display(vision, base, ref, light, False, masks=masks)
    if not abs(front.angle) <= 9:
        raise Reject(code="align_front")
    front = _fit_reference(front)
    # Use identical inputs and commands. Let neither model choose an easier retry.
    reference = vision.studio.prepare_profile(base, masks=masks)
    edited = candidate.prepare_profile(base, masks=masks)
    rows = []
    for command in (60, -60):
        original, changed = reference(command), edited(command)
        row = dict(command=command, pixel_mae=float(cv.absdiff(original, changed).mean()))
        for label, image in (("base", original), ("candidate", changed)):
            try:
                view = _display(vision, image, ref, light, True)
                row[label] = metrics(front, view, command)
            except Reject as exc:
                row[label] = dict(rejected=exc.code)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("front", type=Path, nargs="+")
    parser.add_argument("--detail", action="store_true", help="Compare the decoder edit")
    args = parser.parse_args()
    vision = Vision(verified_root(), cpu=True)
    candidate = candidate_studio(vision.studio, detail=args.detail)
    cases = []
    for index, path in enumerate(args.front):
        try:
            cases.append(dict(case=index, turns=compare(vision, candidate, path.read_bytes())))
        except Reject as exc:
            cases.append(dict(case=index, rejected=exc.code))
    report = dict(variant=_spec(args.detail)[0].name, device=vision.studio.device, cases=cases)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
