"""Run once on a local Standard server with a private, preselected JSONL list.

python -m eval.task_gate runs/tasks.jsonl
{"photo":"a.jpg","lighting":"normal","ids":["123"],"widths_mm":{"123":138}}

Use normal and uneven lighting, distinct photos, and at least one ten-frame
shortlist. Optional widths_mm are independent catalogue references in mm,
not face measurements. No input paths, IDs, photos or sessions are exported.
Success is a local rehearsal, not proof of unseen inputs or judge approval.
Wall time includes upload and response, excluding display and this audit.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import httpx
from PIL import Image

from eval.monitor import _pictures, _yaw
from eval.release_gate import _number, _verify
from tryon.api import MAX_BYTES
from tryon.lineage import SLOTS


def _case(root, line):
    case = json.loads(line)
    ids, lighting = case["ids"], case["lighting"]
    if (lighting not in ("normal", "uneven") or not isinstance(ids, list)
            or not 1 <= len(ids) <= 10
            or not all(isinstance(pid, str) and pid.isascii() and pid.isdigit() for pid in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError
    refs = case.get("widths_mm", {})
    if not isinstance(refs, dict) or not refs.keys() <= set(ids):
        raise ValueError
    for pid in refs:
        _number(refs, pid, positive=True)
    path = (root / case["photo"]).resolve()
    if not path.is_relative_to(root) or not path.is_file() or not 0 < path.stat().st_size <= MAX_BYTES:
        raise ValueError
    return ids, lighting, refs, path


def _check(row, expected, seen):
    if row["passed"] is not True:
        return "blocked"
    _verify(row)
    evidence = row["evidence"]
    fit = evidence["fit"]
    width = ("catalogue_width_mm" if row["fit"]["source"] == "catalog"
             else "estimated_width_mm")
    if (evidence["requested_pid"] != row["pid"] or evidence["release"] != "accepted"
            or evidence["input_photos"] != 1 or evidence["turns"] != "synthesized"
            or evidence["checked_projections"] != list(SLOTS)
            or evidence["verified_yaw_deg"] != dict(zip(SLOTS, [v["yaw"] for v in row["views"]]))
            or fit["face_scale"] != "estimated" or fit[width] != row["fit"]["width_mm"]):
        return "lineage"
    if expected is not None and (width != "catalogue_width_mm" or fit[width] != expected):
        return "reference_mismatch"
    pictures = _pictures(row["images"])
    if pictures is None:
        return "images"
    for rgb, view, (low, high) in zip(pictures, row["views"], [(-13, 13), (-46, -6), (6, 46)]):
        # Compare decoded pixels so changing the JPEG metadata cannot hide reuse.
        digest = hashlib.sha256(rgb).digest()
        if digest in seen:
            seen[digest].add(row["pid"])
        else:
            seen[digest] = {row["pid"]}
        angle = _yaw(rgb)
        if angle is None or not low <= angle <= high or abs(angle - view["yaw"]) > 10:
            return "pose"
    return "ok"


def _inspect(data, ids, refs):
    if data["mode"] != "single" or data.get("retake"):
        return ["retake"] * len(ids)
    rows = data["results"]
    if not isinstance(rows, list):
        raise ValueError
    by_pid = {}
    for row in rows:
        pid = row["pid"]
        if pid not in ids or pid in by_pid:
            return ["unexpected_or_duplicate_product"] * len(ids)
        by_pid[pid] = row
    seen, outcomes = {}, {}
    for pid in ids:
        try:
            outcomes[pid] = _check(by_pid[pid], refs.get(pid), seen) if pid in by_pid else "missing"
        except (KeyError, TypeError, AttributeError, ValueError, OSError, OverflowError,
                Image.DecompressionBombError):
            outcomes[pid] = "invalid_result"
    for owners in seen.values():
        if len(owners) > 1:
            for pid in owners:
                outcomes[pid] = "reused_view"
    return [outcomes[pid] for pid in ids]


def replay(client, manifest):
    root = manifest.resolve().parent
    rows, photos, plan = [], set(), []
    for index, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        ids, lighting, refs, path = _case(root, line)
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in photos:
            raise ValueError
        photos.add(digest)
        plan.append((index, ids, lighting, refs, path, digest))
    for index, ids, lighting, refs, path, digest in plan:
        photo = path.read_bytes()
        if hashlib.sha256(photo).digest() != digest:
            raise ValueError
        start = perf_counter()
        try:
            response = client.post("/api/try", params=dict(ids=",".join(ids), profile="standard"),
                                   content=photo, headers={"Content-Type": "application/octet-stream"})
            wall = perf_counter() - start
            if response.status_code == 200:
                outcomes = _inspect(response.json(), ids, refs)
            else:
                outcomes = ["http_error"] * len(ids)
        except httpx.HTTPError:
            wall = perf_counter() - start
            outcomes = ["transport_error"] * len(ids)
        except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
            outcomes = ["invalid_response"] * len(ids)
        delivered = outcomes.count("ok")
        rows.append(dict(line=index, lighting=lighting, requested=len(ids), delivered=delivered,
                         references=len(refs), wall_seconds=wall, products=outcomes,
                         complete=delivered == len(ids) and wall <= 20))
    if not rows:
        raise ValueError
    completed = sum(r["complete"] for r in rows)
    threshold = len(rows) >= 3 and completed * 100 >= 85 * len(rows)
    coverage = (any(r["requested"] == 10 and r["complete"] for r in rows)
                and len({r["lighting"] for r in rows if r["complete"]}) == 2)
    return dict(attempts=len(rows), completed=completed, meets_completion_threshold=threshold,
                covers_shortlist_and_lighting=coverage, passed=threshold and coverage,
                requested=sum(r["requested"] for r in rows), delivered=sum(r["delivered"] for r in rows),
                independently_referenced=sum(r["references"] for r in rows), rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=95,
                          trust_env=False, follow_redirects=False) as client:
            report = replay(client, args.manifest)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError):
        parser.error("Check the private manifest, distinct photos and local verifier")
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
