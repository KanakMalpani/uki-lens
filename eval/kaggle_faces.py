"""Select independent identities from Kaggle's version 6 actor archive.

The archive is read in place. No filenames or face embeddings enter the
model. Manifest indices and temporary arrays belong in ignored local storage.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path, PurePosixPath
import json
import zipfile

import cv2 as cv
import numpy as np
from PIL import Image

from eval.compare_portrait import verified_root
from eval.portrait_variant import _digest
from tryon.face import Reject, Vision, read_photo, yaw


DATASET = "nagasai524/indian-actor-faces-for-face-recognition"
ARCHIVE = "f72d43e3680f4959d11a209bb7c50ea4a0ed94167bfbedb73c7af493a3df3cf1"


def split_people(names):
    people = sorted(set(names), key=lambda n: sha256(("portrait-v1/" + n).encode()).digest())
    return {n: ("test" if i < 25 else "validation" if i < 43 else "train")
            for i, n in enumerate(people)}


def candidates(archive):
    groups = defaultdict(list)
    for index, entry in enumerate(archive.infolist()):
        path = PurePosixPath(entry.filename)
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png") or entry.file_size > 15000000:
            continue
        groups.setdefault(path.parent.name, [])
        with archive.open(entry) as stream, Image.open(stream) as im:
            w, h = im.size
        if 256 <= w <= 4096 and .5 <= w/h <= 1.1 and h <= 4096:
            groups[path.parent.name].append((-min(w, 720), index))
    return groups


def weights(points, masks):
    """Sample the visible face with additional support at eyes and lower contour."""
    p = points[:, :2].round().astype(np.int32)
    face = np.zeros((640, 640), np.float32)
    cv.fillConvexPoly(face, cv.convexHull(p[:468]), 1.)
    regions = np.zeros_like(face)
    for i in (468, 473):
        cv.ellipse(regions, tuple(p[i]), (50, 29), 0, 0, 360, 2., -1)
    jaw = p[[132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361]]
    cv.polylines(regions, [jaw], False, 1.5, 40)
    foreground = 1. - masks.masks[0].numpy_view()
    support = (face + regions) * np.clip(foreground, 0, 1)
    return cv.resize(support, (256, 256), interpolation=cv.INTER_AREA)


def prepare(source, dest):
    if _digest(source) != ARCHIVE:
        raise ValueError("Expected the pinned Kaggle archive (v6)")
    dest.mkdir(parents=True, exist_ok=False)
    vision = Vision(verified_root(), cpu=True)
    chosen, fingerprints = [], []
    with zipfile.ZipFile(source) as archive:
        groups = candidates(archive)
        splits = split_people(groups)
        for number, person in enumerate(sorted(groups)):
            split = splits[person]
            count = 0
            for _, index in sorted(groups[person]):
                blob = archive.read(archive.infolist()[index])
                try:
                    photo = read_photo(blob)
                    aligned, points, _, info, masks = vision.prepare(
                        photo, turned=True, return_masks=True, turn_degrees=None)
                except (Reject, cv.error):
                    continue
                if (info.get("isolated_foreground") or info["sharpness"] < 18 or
                        abs(yaw(points)) > (30 if split == "train" else 9)):
                    continue
                # Ignore repeats even when two different folders contain the same photo.
                tiny = cv.resize(cv.cvtColor(aligned[170:495, 185:455], cv.COLOR_BGR2GRAY),
                                 (16, 16), interpolation=cv.INTER_AREA)
                if any(cv.absdiff(tiny, other).mean() < 5 for other in fingerprints):
                    continue
                fingerprints.append(tiny)
                name = f"{number:03d}-{count}"
                np.savez(dest / name, image=aligned, support=weights(points, masks))
                chosen.append(dict(id=name, person=number, split=split, index=index,
                                   digest=sha256(blob).hexdigest(), yaw=round(yaw(points), 2)))
                count += 1
                if count == (2 if split == "train" else 1):
                    break
            if number % 20 == 0:
                print("folders", number, "accepted", len(chosen), flush=True)
    (dest / "split.json").write_text(json.dumps(chosen, indent=2))
    for split in ("train", "validation", "test"):
        rows = [r for r in chosen if r["split"] == split]
        print(split, len(rows), "images from", len({r["person"] for r in rows}), "people")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.dest)
