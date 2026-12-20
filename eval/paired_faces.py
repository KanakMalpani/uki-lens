"""Build a local set of same-folder front/turned pairs with disjoint people."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path, PurePosixPath
import threading
import zipfile

import cv2 as cv
import numpy as np

from .compare_portrait import verified_root
from .portrait_variant import _digest
from tryon.face import (FeatureReader, Reject, Vision, adjust_exposure, distance,
                        read_photo, studio_alignment, yaw)


SOURCES = {
    "indian104": ("s4m0707/face-detection-and-recognition", 1, "MIT",
                  "4820b0cfd506ea3dab4f9553baf1df3b41c785e2ef53659987b43fa47b25c3c6"),
    "south24": ("gunarakulangr/south-indian-celebrity-dataset", 1, "CC BY 4.0",
                "857b48b536040a1f6b0d72f9115aff8833ff8b8cc31b32fd6573bc5102a5e2c2"),
}


def detect(mesh, image):
    h, w = image.shape[:2]
    ratio = min(1., 610/max(h, w))
    if min(h, w) / max(h, w) < .38:
        raise Reject()
    if ratio < 1:
        image = cv.resize(image, (round(w*ratio), round(h*ratio)), interpolation=cv.INTER_AREA)
    pad = round(.11 * max(image.shape[:2]))
    frame = cv.copyMakeBorder(image, pad, pad, pad, pad, cv.BORDER_CONSTANT, value=(105,)*3)
    faces = mesh.process(cv.cvtColor(frame, cv.COLOR_BGR2RGB)).multi_face_landmarks
    if not faces or len(faces) != 1:
        raise Reject()
    a, b = frame.shape[:2]
    points = np.array([(p.x*b-pad, p.y*a-pad, p.z*b) for p in faces[0].landmark], np.float32)
    return points / ratio


def scan(archive):
    local = threading.local()
    entries = archive.infolist()
    names = sorted({PurePosixPath(e.filename).parent.name for e in entries})
    groups = {name: n for n, name in enumerate(names)}

    def measure(item):
        if not hasattr(local, "mesh"):
            local.mesh = Vision._new_mesh()
        index, blob = item
        try:
            image = read_photo(blob)
            p = detect(local.mesh, image)
            angle = yaw(p)
            h, w = image.shape[:2]
            person = PurePosixPath(entries[index].filename).parent.name
            if np.isfinite(angle):
                return [groups[person], index, w, h, round(angle, 3), round(float(p[152,1]-p[10,1]), 1)]
        except (Reject, cv.error):
            pass
        return None

    source = ((i, archive.read(e)) for i, e in enumerate(entries)
              if e.file_size <= 15_000_000 and PurePosixPath(e.filename).suffix.lower()
              in (".jpg", ".jpeg", ".webp", ".png"))
    result = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        while batch := list(islice(source, 75)):
            result.extend(r for r in pool.map(measure, batch) if r)
    return result


def partition(groups):
    """Hash after identity grouping, so neither side can change partitions."""
    order = sorted(set(groups), key=lambda k: sha256(("pair-v1/" + k).encode()).digest())
    held = max(1, round(.18 * len(order)))
    return {g: ("test" if i < held else "validation" if i < 2*held else "train")
            for i, g in enumerate(order)}


def canonical(image, p):
    eyes = p[[468, 473], :2]
    h, w = image.shape[:2]
    if np.any(eyes < 2) or np.any(eyes >= [w-2, h-2]):
        raise Reject()
    roll = float(np.degrees(np.arctan2(*(eyes[1]-eyes[0])[::-1])))
    if abs(roll) > 19 or distance(p, 10, 152) < 130:
        raise Reject()
    scale = min(254 / distance(p, 234, 454), 328 / distance(p, 10, 152))
    matrix, scale = studio_alignment(eyes.mean(axis=0), roll, scale, h)
    aligned = cv.warpAffine(image, matrix, (640, 640), flags=cv.INTER_CUBIC, borderValue=(255,)*3)
    p[:, :2] = cv.transform(p[None, :, :2], matrix)[0]
    p[:, 2] *= scale
    aligned, info = adjust_exposure(aligned)
    if info["sharpness"] < 16:
        raise Reject()
    return aligned, p


def collect(key, archive, rows, reader, mesh, segment):
    by_folder = defaultdict(list)
    entries = archive.infolist()
    for _, idx, _, _, angle, size in rows:
        if size >= 130 and (abs(angle) <= 10 or 32 <= abs(angle) <= 69):
            by_folder[PurePosixPath(entries[idx].filename).parent.name].append((idx, angle, size))

    def load(idx):
        blob = archive.read(entries[idx])
        im = read_photo(blob)
        im, points = canonical(im, detect(mesh, im))
        masks = segment(im).confidence_masks
        if masks[5].numpy_view()[242:344, 210:430].mean() > .04:
            raise Reject()
        return (im, points, reader.feature(im, points), sha256(blob).hexdigest(), idx)

    for name in sorted(by_folder):
        records = by_folder[name]
        fronts = sorted((abs(a)-min(size,500)/70, i) for i,a,size in records if abs(a)<=10 and size>=165)
        sides = sorted((abs(58-abs(a))-min(size,500)/70, i) for i,a,size in records if abs(a)>=32)
        if not fronts or not sides:
            continue
        candidates = []
        for _, i in fronts[:5]:
            try:
                front = load(i)
                if abs(yaw(front[1])) <= 10:
                    candidates.append(front)
            except (Reject, cv.error):
                continue
        if not candidates:
            continue
        found = {}
        for _, i in sides[:10]:
            try:
                side = load(i)
            except (Reject, cv.error):
                continue
            angle = yaw(side[1])
            if not 32 <= abs(angle) <= 69:
                continue
            front = max(candidates, key=lambda f: float(f[2] @ side[2]))
            similarity = float(front[2] @ side[2])
            sign = int(np.sign(angle))
            if similarity < .435 or not np.isfinite(similarity):
                continue
            if found and float(next(iter(found.values()))[0][2] @ front[2]) < .45:
                continue
            score = min(abs(angle), 58) + 12*similarity
            if sign not in found or score > found[sign][2]:
                found[sign] = (front, side, score)
        if found:
            group = key + "-" + sha256(name.encode()).hexdigest()[:14]
            yield group, list(found.values())


def prepare(workspace, dest):
    cv.setNumThreads(2)
    root = verified_root()
    reader = FeatureReader(root.parent / "sface.onnx")
    mesh = Vision._new_mesh()
    # Segment unaltered photos and reject existing eyewear, including on deep
    # profiles outside the shopper upload limit. Never clean training targets.
    vision = object.__new__(Vision)
    vision._segment_path = root.parent / "studio.tflite"
    vision.segment = vision._new_segmenter()
    dest.mkdir(exist_ok=False)
    accepted, embeddings, seen = [], [], set()
    for key, (_, _, _, expected) in SOURCES.items():
        path = workspace / (key + ".zip")
        if _digest(path) != expected:
            raise ValueError("Wrong archive for " + key)
        with zipfile.ZipFile(path) as archive:
            index = workspace / (key + ".json")
            if not index.exists():
                index.write_text(json.dumps(scan(archive)))
            rows = json.loads(index.read_text())
            for group, pairs in collect(key, archive, rows, reader, mesh, vision._segment_input):
                face_vectors = np.stack([p[0][2] for p in pairs])
                hashes = {item[3] for f,s,_ in pairs for item in (f,s)}
                # Drop likely cross-folder repeats, without retaining embeddings.
                if hashes & seen or (embeddings and (face_vectors @ np.stack(embeddings).T).max() >= .42):
                    continue
                embeddings.extend(face_vectors)
                seen.update(hashes)
                for front, side, _ in pairs:
                    uid = f"pair{len(accepted):04d}"
                    np.savez(dest/(uid+".npz"), front=front[0], side=side[0],
                             front_points=front[1], side_points=side[1])
                    accepted.append(dict(id=uid, person=group, source=key,
                                         front=front[4], side=side[4],
                                         front_hash=front[3], side_hash=side[3],
                                         front_yaw=yaw(front[1]), side_yaw=yaw(side[1])))
        print(key, "cumulative pairs", len(accepted), flush=True)
    assignments = partition(r["person"] for r in accepted)
    for row in accepted:
        row["split"] = assignments[row["person"]]
    (dest/"pairs.json").write_text(json.dumps(accepted, indent=2, allow_nan=False))
    print("folders", Counter(assignments.values()), "pairs", Counter(r["split"] for r in accepted))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.workspace, args.dest)
