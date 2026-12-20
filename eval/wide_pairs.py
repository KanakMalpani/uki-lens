"""Extend the previous split with distinct, measured 55 to 65 degree profiles."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

import cv2 as cv
import numpy as np

from .compare_portrait import verified_root
from .paired_decoder import check_pairs
from .paired_faces import SOURCES, canonical, detect, scan
from .portrait_variant import _digest
from tryon.face import FeatureReader, Reject, Vision, yaw


ADDITIONAL = {
    "bolly": ("rpjinu/bollywood-celebrity-dataset", 1, "MIT",
              "1d054785711ce5febb2da8fa7595a84bd55813a041399203593dd1682c612364"),
    "indfn": ("sudhanshu2198/indian-celebtities-face-recognition", 3, "Apache-2.0",
              "9f5ae3d874e011286f49743e6761e05c31876ead69789ad4cfa8cc5561173f98"),
}


def bucket(angle):
    if abs(angle) <= 10:
        return "front"
    if 55 <= abs(angle) <= 65:
        return "side"
    return None


def grouping(name):
    return "".join(c for c in name.lower() if c.isalpha())


def thumbnail(im):
    gray = cv.cvtColor(im[157:507, 162:478], cv.COLOR_BGR2GRAY)
    return cv.resize(gray, (24,24), interpolation=cv.INTER_AREA)


def reserve(person):
    rank = int(sha256(("wide-v1/" + person).encode()).hexdigest()[:8], 16) % 10
    return "test" if rank < 2 else "validation" if rank < 4 else "train"


def select_groups(archive, index):
    groups = defaultdict(lambda: {"front": [], "side": []})
    files = archive.infolist()
    for _, i, _, _, angle, size in index:
        kind = bucket(angle)
        if kind and size >= 112:
            name = PurePosixPath(files[i].filename).parent.name
            groups[name][kind].append((i, size, angle))
    return {k:v for k,v in groups.items() if v["front"] and v["side"]}


def prepare(previous, workspace, dest):
    from tryon.face import read_photo
    root = verified_root()
    cv.setNumThreads(2)
    mesh = Vision._new_mesh()
    reader = FeatureReader(root.parent / "sface.onnx")
    vision = object.__new__(Vision)
    vision._segment_path = root.parent/"studio.tflite"
    vision.segment = vision._new_segmenter()
    rows = json.loads((previous/"data/pairs.json").read_text())
    check_pairs(rows)
    dest.mkdir(exist_ok=False)
    original = {r["person"]:r["split"] for r in rows}
    saved = {r[k] for r in rows for k in ("front_hash", "side_hash")}
    subjects, snapshots, names = [], [], {}
    for row in rows:
        src = previous/"data"/(row["id"]+".npz")
        shutil.copyfile(src, dest/src.name)
        with np.load(src, allow_pickle=False) as data:
            subjects.append((row["person"], reader.feature(data["front"], data["front_points"])))
            snapshots.append(thumbnail(data["side"]))

    def load(i):
        e = files[i]
        if e.file_size > 15_000_000:
            raise Reject()
        blob = archive.read(e)
        raw = read_photo(blob)
        points = detect(mesh, raw)
        # Measure the angle on original pixels, before scaling tight crops.
        angle = yaw(points)
        height = float(np.linalg.norm(points[152,:2]-points[10,:2]))
        if height < 112:
            raise Reject()
        if height < 135:
            raw = cv.resize(raw, None, fx=1.25, fy=1.25, interpolation=cv.INTER_CUBIC)
            points *= 1.25
        image, points = canonical(raw, points)
        segmentation = vision._segment_input(image)
        if segmentation.confidence_masks[5].numpy_view()[242:344,210:430].mean() > .04:
            raise Reject()
        return dict(image=image, points=points, angle=angle, size=height, idx=i,
                    feat=reader.feature(image, points), digest=sha256(blob).hexdigest())

    for key, spec in (ADDITIONAL | SOURCES).items():
        parent = workspace if key in ADDITIONAL else previous
        path = parent / (key+".zip")
        if _digest(path) != spec[3]:
            raise ValueError("Archive mismatch for "+key)
        before = len(rows)
        with zipfile.ZipFile(path) as archive:
            files = archive.infolist()
            index = parent / (key+".json")
            if not index.exists():
                index.write_text(json.dumps(scan(archive)))
            groups = select_groups(archive, json.loads(index.read_text()))
            for name, entries in sorted(groups.items()):
                fronts, sides = [], []
                for i, _, _ in sorted(entries["side"], key=lambda r:-r[1]):
                    try:
                        side = load(i)
                    except (Reject, cv.error):
                        continue
                    if bucket(side["angle"]) != "side" or side["digest"] in saved:
                        continue
                    tiny = thumbnail(side["image"])
                    if any(cv.absdiff(tiny, t).mean() < 6. for t in snapshots):
                        continue
                    sides.append(side)
                if not sides:
                    continue
                for i, _, _ in sorted(entries["front"], key=lambda r: abs(r[2])-min(r[1],550)/60)[:9]:
                    try:
                        front = load(i)
                    except (Reject, cv.error):
                        continue
                    if bucket(front["angle"]) == "front" and front["digest"] not in saved:
                        fronts.append(front)
                if not fronts:
                    continue
                known = key + "-" + sha256(name.encode()).hexdigest()[:14]
                for side in sides:
                    front = max(fronts, key=lambda f: float(f["feat"] @ side["feat"]))
                    score = float(front["feat"] @ side["feat"])
                    if not np.isfinite(score) or score < .435:
                        continue
                    # Use only the manifest's existing split if either the folder
                    # or a frontal resemblance suggests an existing person.
                    matches = {k for k,v in subjects if float(front["feat"] @ v) >= .40}
                    if known in original:
                        matches.add(known)
                    alias = grouping(name)
                    if alias in names and len(alias) > 4:
                        matches.add(names[alias])
                    if len(matches) > 1:
                        continue
                    person = next(iter(matches), known)
                    split = original.setdefault(person, reserve(person))
                    tiny = thumbnail(side["image"])
                    if any(cv.absdiff(tiny,t).mean() < 6. for t in snapshots):
                        continue
                    if side["digest"] in saved:
                        continue
                    uid = "wide%04d" % len(rows)
                    np.savez(dest/(uid+".npz"), front=front["image"], side=side["image"],
                             front_points=front["points"], side_points=side["points"])
                    rows.append(dict(id=uid, person=person, split=split, source=key,
                                     front=front["idx"], side=side["idx"],
                                     front_hash=front["digest"], side_hash=side["digest"],
                                     front_yaw=front["angle"], side_yaw=side["angle"],
                                     side_height=side["size"]))
                    saved.update([side["digest"],front["digest"]])
                    snapshots.append(tiny)
                    subjects.append((person,front["feat"]))
                    names[alias] = person
                    original[known] = split
        print(key,"added",len(rows)-before,flush=True)
    check_pairs(rows)
    manifest = dest/"pairs.json"
    manifest.write_text(json.dumps(rows, indent=2, allow_nan=False))
    print("deep turns",Counter(r["split"] for r in rows if bucket(r["side_yaw"])=="side"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.previous,args.workspace,args.dest)
