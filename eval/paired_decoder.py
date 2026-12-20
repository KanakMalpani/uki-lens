"""Train a native RGB projection from actual front/side pairs in local storage."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

from .compare_portrait import verified_root
from .native_decoder import (SEED, check_groups, projection_samples, reconstruction,
                             save_checkpoint, solve)
from .paired_faces import SOURCES, detect
from .portrait_variant import _digest
from tryon.face import Reject, Vision, yaw
from tryon.studio import Studio


def check_pairs(rows):
    photos = {}
    for row in rows:
        if (row["front_hash"] == row["side_hash"] or abs(row["front_yaw"]) > 10
                or not 32 <= abs(row["side_yaw"]) <= 69):
            raise ValueError("Expected a distinct front and side")
        for key in ("front_hash", "side_hash"):
            if photos.setdefault(row[key], row["person"]) != row["person"]:
                raise ValueError("Overlapping photos")
    check_groups([dict(r, digest=r["side_hash"]) for r in rows])


def regions(p):
    """Eye, beard/jaw and cheek in a 512px face, corresponding by visible side."""
    right = yaw(p) > 0
    eye = [33, 133] if right else [263, 362]
    jaw = [172, 136, 150, 149, 176] if right else [397, 365, 379, 378, 400]
    cheek = 205 if right else 425
    h = float(np.linalg.norm(p[152,:2]-p[10,:2]))
    if not 140 <= h <= 415:
        raise Reject()
    centre = p[eye, :2].mean(axis=0)
    lower = .76*p[jaw,:2] + .24*p[cheek,:2]
    areas = np.zeros((3,512,512), np.float32)
    cv.ellipse(areas[0], tuple(np.rint(centre).astype(int)), (round(.115*h), round(.068*h)),
               0, 0, 360, 1., -1)
    cv.polylines(areas[1], [lower.round().astype(np.int32)], False, 1., round(.085*h))
    cv.circle(areas[2], tuple(p[cheek,:2].round().astype(int)), round(.08*h), 1., -1)
    if areas.sum(axis=(1,2)).min() < 225:
        raise Reject()
    return areas


def contrast(image, areas):
    """Robust band energy, normalized for local illumination."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv.GaussianBlur(gray, (0,0), 1.65)
    signal = (cv.GaussianBlur(gray, (0,0), .62)-smooth)/np.maximum(40, smooth)
    return np.array([np.sqrt(np.mean(np.minimum(signal[mask > .5]**2, .32**2))) for mask in areas])


def paired_target(observed, predicted, areas):
    # Different expressions and lighting make a pixelwise side loss invalid.
    # Learn local contrast differences without copying unregistered pixels.
    if min(observed.min(), predicted.min()) <= .001 or not np.isfinite(observed+predicted).all():
        raise Reject()
    gain = np.clip(observed / predicted - 1., -.18, .50)
    smooth = np.stack([cv.GaussianBlur(m, (0,0), 3) for m in areas])
    target = (gain[:,None,None]*smooth).sum(0)/np.maximum(smooth.sum(0), 1.)
    support = (smooth/np.maximum(smooth.sum((1,2), keepdims=True),1)).sum(0)
    return target, cv.resize(support, (256,256), interpolation=cv.INTER_AREA)


def as_image(logits):
    rgb = F.pixel_shuffle(logits, 2).sigmoid()[0]
    return cv.cvtColor((rgb.permute(1,2,0)*255).round().byte().cpu().numpy(), cv.COLOR_RGB2BGR)


@torch.inference_mode()
def example(studio, mesh, path, row):
    with np.load(path, allow_pickle=False) as data:
        front, side = data["front"], data["side"]
        ref = cv.resize(side, (512,512), interpolation=cv.INTER_AREA)
        areas = regions(data["side_points"] * .8)
        # The motion command uses the opposite sign to measured yaw.
        features, logits = reconstruction(studio, front, -row["side_yaw"])
    pred = as_image(logits)
    points = detect(mesh, pred)
    if abs(yaw(points)-row["side_yaw"]) > 12:
        raise Reject()
    predicted_areas = regions(points)
    observed = contrast(ref, areas)
    original = contrast(pred, predicted_areas)
    target, support = paired_target(observed, original, predicted_areas)
    return features, logits, target, support, observed, original, predicted_areas


@torch.inference_mode()
def train(studio, mesh, folder, rows, *, wide_weight=1.):
    rng = np.random.default_rng(SEED)
    gram, cross = torch.zeros((384,384),dtype=torch.float64), torch.zeros((384,4),dtype=torch.float64)
    used = []
    for row in rows:
        if row["split"] != "train":
            continue
        try:
            x, y, gain, mask, *_ = example(studio, mesh, folder/(row["id"]+".npz"), row)
        except (Reject, cv.error):
            continue
        g, c = projection_samples(x, y, mask, rng, gain_map=gain)
        weight = wide_weight if 55 <= abs(row["side_yaw"]) <= 65 else 1.
        gram += weight*g
        cross += weight*c
        used.append(row)
    if len(used) < 10:
        raise ValueError("Insufficient usable training pairs")
    return solve(gram, cross), used


@torch.inference_mode()
def assess(studio, mesh, folder, rows, split, delta, strengths):
    """Keep regions fixed across weights. Score real-side log contrast mismatch."""
    if split not in ("validation", "test"):
        raise ValueError("Use independent pairs")
    results = []
    for row in rows:
        if row["split"] != split:
            continue
        try:
            x, y, _, _, true, base, masks = example(studio, mesh, folder/(row["id"]+".npz"), row)
        except (Reject, cv.error):
            continue
        head = studio.decode.conv_img[0]
        for strength in strengths:
            if strength:
                weight = head.weight + strength*delta.to(head.weight.device)
                pred = F.conv2d(x, weight.to(x.dtype), head.bias.to(x.dtype), padding=1)
                output = contrast(as_image(pred.float()), masks)
            else:
                output = base
            loss = np.abs(np.log(np.maximum(output,1e-5)/true))
            results.append(dict(pair=row["id"], strength=strength, error=loss.tolist()))
    if not results:
        raise ValueError("No comparable pairs")
    scores = {s: np.mean([r["error"] for r in results if r["strength"] == s], axis=0).tolist()
              for s in strengths}
    return scores, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--wide", action="store_true", help="Give 55-65 degree pairs fourfold weight")
    args = parser.parse_args()
    manifest = args.data/"pairs.json"
    rows = json.loads(manifest.read_text())
    check_pairs(rows)
    args.output.mkdir(exist_ok=False)
    studio = Studio(verified_root(), cpu=args.cpu)
    mesh = Vision._new_mesh()
    weight = 4. if args.wide else 1.
    delta, used = train(studio, mesh, args.data, rows, wide_weight=weight)
    print("trained", len(used), "pairs", len(set(r["person"] for r in used)), "folders", flush=True)
    val, validation = assess(studio, mesh, args.data, rows, "validation", delta, [0., .5, 1.])
    strength = min((.5, 1.), key=lambda s: np.mean(val[s]))
    print("validation", val, "strength", strength, flush=True)
    test, results = assess(studio, mesh, args.data, rows, "test", delta, [0., strength])
    print("test", test, flush=True)
    catalogue = SOURCES
    if args.wide:
        from .wide_pairs import ADDITIONAL
        catalogue = SOURCES | ADDITIONAL
    sources = {k:dict(dataset=slug, version=v, license=lic, archive_sha256=d)
               for k,(slug,v,lic,d) in catalogue.items() if any(r["source"]==k for r in rows)}
    provenance = dict(sources=sources, pairs_sha256=_digest(manifest), pairing="regional log contrast",
                      pairs=len(used), wide_weight=weight,
                      wide_pairs=sum(55 <= abs(r["side_yaw"]) <= 65 for r in used),
                      source_counts=dict(Counter(r["source"] for r in used)))
    photos = {}
    for row in used + [r for r in rows if r["split"] != "train"]:
        for key in ("front_hash", "side_hash"):
            digest = row[key]
            photos[digest] = dict(digest=digest, split=row["split"], person=row["person"])
    weights = save_checkpoint(args.output/"checkpoint", delta, strength, list(photos.values()),
                              provenance=provenance)
    report = dict(weights=weights, train_ids=[r["id"] for r in used],
                  validation=validation, test=results, validation_means=val, test_means=test)
    (args.output/"summary.json").write_text(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
