"""Offline side-photo and perforation checks. Print only aggregate evidence.

Run python -m eval.temple_audit --data DIR [--reference-pid PID].
Use the optional reference to require the particular product under review.
No wearer photos, model inference, network requests or file writes.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np

from tryon.catalog import catalog, crop, cutout
from tryon.face import read_photo
from tryon.render import _hinge
from tryon.temple import extract_panel, panel_for, place_panel


def _islands(mask):
    """Exclude the outside background even when a hole touches a strip edge."""
    h, w = mask.shape
    _, _, stats, centres = cv.connectedComponentsWithStats(mask.astype(np.uint8))
    x, y, width, height, area = stats[1:].T
    inside = (x > 0) & (y > 0) & (x + width < w) & (y + height < h)
    return centres[1:][inside], stats[1:][inside]


def source_cluster(photo):
    """Look for a vertical column independently of the extractor's fixed ROI.

    Use the tightly cropped photograph, brighter cores, 8-connectivity and
    relative sizes. Reject a row of lettering and distant studio reflections.
    """
    h, w = photo.shape[:2]
    points, stats = _islands(photo.min(2) > 228)
    _, _, cw, ch, area = stats.T
    ok = ((area >= max(3, h*w*.00004)) & (area < .0015*h*w)
          & (ch >= .008*h) & (ch < .09*h) & (cw < .04*w)
          & (area > cw*ch*.43) & (ch > cw*.65) & (ch < cw*4))
    points = points[ok]
    best = 0
    for centre in points[:, 0]:
        rows = points[np.abs(points[:, 0]-centre) < .048*w, 1]
        if np.ptp(rows) > .36*h and (rows < .43*h).sum() >= 4 and (rows > .57*h).sum() >= 4:
            best = max(best, len(rows))
    return best


def openings(rgba):
    """Count only nearly transparent enclosed regions, on both sides of the arm."""
    if (rgba.ndim != 3 or rgba.shape[2] != 4 or not np.isfinite(rgba).all()
            or np.any(rgba < 0) or np.any(rgba[:, :, 3] > 1)
            or np.any(rgba[:, :, :3] > 255*rgba[:, :, 3:] + .001)):
        raise ValueError("Invalid premultiplied panel")
    points, stats = _islands(rgba[:, :, 3] < .10)
    rows = points[stats[:, 4] > 4, 1]
    above = int(np.count_nonzero(rows < len(rgba)/2))
    return above, len(rows)-above


def projected(panel, opacity, degrees):
    """Exercise actual side placement on the product outline without a portrait."""
    h, w = opacity.shape
    angle = math.radians(degrees)
    height = 300*h/w
    corners = []
    for x, y in ((-1,-1), (1,-1), (1,1), (-1,1)):
        depth = 1 + x*.13*math.sin(angle)
        corners.append((256 + 150*x*math.cos(angle)/depth, 300 + y*height*.5/depth))
    matrix = cv.getPerspectiveTransform(np.float32([[0,0], [w-1,0], [w-1,h-1], [0,h-1]]),
                                        np.float32(corners))
    hinge = _hinge(opacity, degrees > 0)
    if hinge is None:
        return 0, 0
    layer = place_panel(panel, opacity, matrix, angle, degrees > 0, height, hinge)
    return openings(layer[2]) if layer is not None else (0, 0)


def audit(frames, reference_pid=None):
    issues, counts, seen = Counter(), Counter(), set()
    projected_min = {}
    for pid, frame in frames.items():
        if (pid != frame.pid or frame.front.parent.name != pid
                or (frame.temple and (frame.temple.is_symlink()
                    or frame.temple.resolve().parent != frame.front.resolve().parent))):
            issues["foreign_source"] += 1
            continue
        panel = panel_for(frame)
        cores = 0
        if frame.temple is not None:
            counts["side_files"] += 1
            try:
                cores = source_cluster(crop(frame.temple))
            except (ValueError, OSError, cv.error):
                counts["unreadable_sides"] += 1
        if cores >= 16:
            counts["source_candidates"] += 1
        if panel is None:
            if cores >= 16:
                issues["candidate_missing"] += 1
            continue
        counts["panels"] += 1
        counts["reference_matches"] += int(pid == reference_pid)
        if cores < 16:
            issues["unsupported_panel"] += 1
            continue
        # Compare both textures against a fresh read, bypassing the loader cache.
        fresh = extract_panel(read_photo(frame.temple.read_bytes()))
        if (fresh is None or fresh.holes != panel.holes or fresh.arm_position != panel.arm_position
                or not np.array_equal(panel.strip, fresh.strip)
                or not np.array_equal(panel.arm, fresh.arm)):
            issues["source_mismatch"] += 1
            continue
        fingerprint = hashlib.sha256(panel.strip.tobytes()).digest()
        if fingerprint in seen:
            issues["duplicate_panel"] += 1
        seen.add(fingerprint)
        counts["detected_components"] += int(panel.holes)
        counts["source_cores"] += cores
        try:
            holes = openings(panel.strip)
            counts["strip_openings"] += sum(holes)
            if min(holes) < 4 or sum(holes) < 16:
                issues["sealed_strip"] += 1
            opacity = cutout(frame)[1]
            for angle in (-32, -24, 24, 32):
                turns = projected(panel, opacity, angle)
                key = str(angle)
                projected_min[key] = min(sum(turns), projected_min.get(key, sum(turns)))
                if min(turns) < 4 or sum(turns) < 16:
                    issues["sealed_projection"] += 1
        except (OSError, ValueError, cv.error):
            issues["invalid_geometry"] += 1
    if not counts["panels"]:
        issues["no_positive_control"] += 1
    if counts["unreadable_sides"]:
        issues["incomplete_scan"] += counts["unreadable_sides"]
    if reference_pid is not None and counts["reference_matches"] != 1:
        issues["missing_reference"] += 1
    return dict(passed=not issues, products=len(frames), side_files=counts["side_files"],
                unreadable_sides=counts["unreadable_sides"], candidates=counts["source_candidates"],
                panels=counts["panels"], reference_matched=bool(counts["reference_matches"])
                if reference_pid is not None else None, detected_components=counts["detected_components"],
                source_cores=counts["source_cores"], strip_openings=counts["strip_openings"],
                minimum_openings_by_angle=projected_min, issues=dict(issues))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("../datasets/tryon"))
    parser.add_argument("--reference-pid")
    args = parser.parse_args(argv)
    try:
        _, frames = catalog(args.data)
        evidence = audit(frames, args.reference_pid)
    except (OSError, ValueError, cv.error):
        print(json.dumps({"passed":False, "error":"Catalogue audit unavailable"}))
        return 2
    print(json.dumps(evidence, indent=2))
    return 0 if evidence["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
