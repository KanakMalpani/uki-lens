"""Replay private triplets on the local --deep-turns server. No images are saved.

uv run --locked python -m eval.profile_gate runs/profiles.jsonl
One object per line, paths under the manifest directory:
{"pid":"1","front":"a/front.jpg","right":"a/right.jpg","left":"a/left.jpg"}

Rows identify attempts only by line. Yaw and compute are engine estimates.
Client wall time covers multipart upload through response, excluding display.
Exit 0 requires every line to deliver all views, both turns in band, within
20 seconds wall time and 20 loaded engine paise per set at both the server
and selected rates, with no outstanding review flag. This is a local
regression check, independent of the single-selfie benchmark.
"""

import argparse
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import httpx

from eval.monitor import _pictures
from tryon.api import MAX_BYTES, RETAKE_CODES
from tryon.engine import price
from tryon.evaluation import _percentile

SLOTS = ("front", "right", "left")
UTILIZATION = .60


def _files(root, case):
    files = {}
    for slot in SLOTS:
        path = (root / case[slot]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > MAX_BYTES:
            raise ValueError
        files[slot] = (slot + ".jpg", path.read_bytes(), "image/jpeg")
    return files


def _valid(value):
    return type(value) in (int, float) and isfinite(value)


def _inspect(data, pid):
    views = data["views"]
    if (data["pid"] != pid or data["mode"] != "three" or data["target"] != 60
            or not isinstance(views, list) or len(views) != 2
            or any(key in data for key in ("actions", "eligible_actions", "session"))):
        raise ValueError
    seconds, loaded = data["seconds"], data["loaded_paise"]
    if not all(_valid(n) and n > 0 for n in (seconds, loaded)):
        raise ValueError

    review = data.get("review_required", False)  # Older previews omit this field.
    if type(review) is not bool:
        raise ValueError
    row = dict(engine_seconds=seconds, engine_loaded_paise=loaded, review_required=review)
    images = []
    for slot, view, sign in zip(SLOTS, [data["front"], *views], (0, -1, 1)):
        if slot != "front" and view["image"] is None:
            row[slot] = None
            continue
        images.append(view["image"])
        yaw, source = view["yaw"], view["source"]
        if not _valid(yaw) or abs(yaw) > 90 or source not in ("supplied", "generated"):
            raise ValueError
        if not sign and (abs(yaw) > 9 or source != "supplied"):
            raise ValueError
        if sign and sign * yaw <= 0:
            raise ValueError
        row[slot] = dict(yaw=yaw, source=source)
        if sign:
            row[slot]["in_band"] = 55 <= sign * yaw <= 65
            # A supplied profile can also be the first choice. The old API
            # exposes no retry flag. Keep inferred shallow returns separate.
            row[slot]["shallow_supplied"] = source == "supplied" and abs(yaw) < 55
            flag = view.get("fallback")
            row[slot]["fallback"] = flag if type(flag) is bool else None

    complete = len(images) == 3
    if len(images) < 2 or data["complete"] is not complete:
        raise ValueError
    if complete and _pictures(images) is None:
        raise ValueError
    row.update(outcome="complete" if complete else "partial",
               both_in_band=complete and row["right"]["in_band"] and row["left"]["in_band"])
    return row


def _attempt(client, root, line, hourly):
    try:
        case = json.loads(line)
        pid = case["pid"]
        if not isinstance(pid, str) or not pid.isascii() or not pid.isdigit():
            raise ValueError
        files = _files(root, case)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError):
        return dict(outcome="invalid_input")

    start = perf_counter()
    try:
        response = client.post("/api/profile-turn", params=dict(ids=pid, target=60, complete=1),
                               files=files)
    except httpx.HTTPError:
        return dict(outcome="transport_error", wall_seconds=perf_counter()-start)
    wall = perf_counter()-start
    row = dict(status=response.status_code, wall_seconds=wall,
               wall_loaded_paise=price(wall, hourly)/UTILIZATION)
    if response.status_code != 200:
        row["outcome"] = "rejected" if response.status_code in (400, 413) else "http_error"
        try:
            code = response.json().get("code")
            if code in RETAKE_CODES or code == "align_front":
                row["code"] = code
        except (AttributeError, ValueError, TypeError):
            pass
        return row
    try:
        row.update(_inspect(response.json(), pid))
        # Server pricing can differ from --hourly-usd. Keep both visible.
        estimate = price(row["engine_seconds"], hourly) / UTILIZATION
        if not isfinite(estimate):
            raise ValueError
        row["selected_rate_loaded_paise"] = estimate
        row["within_engine_budget"] = max(estimate, row["engine_loaded_paise"]) <= 20
    except (AttributeError, ValueError, TypeError, KeyError, OverflowError, OSError, IndexError):
        row["outcome"] = "invalid_preview"
    return row


def replay(client, manifest, hourly=1.861):
    if not _valid(hourly) or hourly <= 0:
        raise ValueError
    root = manifest.resolve().parent
    with manifest.open(encoding="utf-8-sig") as stream:
        rows = [dict(line=i, **_attempt(client, root, line, hourly))
                for i, line in enumerate(stream, 1) if line.strip()]
    if not rows:
        raise ValueError
    complete = [r for r in rows if r["outcome"] == "complete"]
    qualified = [r for r in complete if r["both_in_band"] and not r["review_required"]
                 and r["wall_seconds"] <= 20 and r["within_engine_budget"]]
    turns = [r[slot] for r in rows for slot in SLOTS[1:] if r.get(slot)]
    walls = [r["wall_seconds"] for r in rows if "wall_seconds" in r]
    # Rejections have no engine bill. Price all observed request times at
    # the same rate and keep this proxy separate from reported engine costs.
    unit = qualifying_unit = None
    if complete and all("wall_loaded_paise" in r for r in rows):
        total = sum(r["wall_loaded_paise"] for r in rows)
        unit = total / len(complete)
        if qualified:
            qualifying_unit = total / len(qualified)
    return dict(attempts=len(rows), completed=len(complete),
                qualified=len(qualified), passed=len(qualified) == len(rows),
                completed_requiring_review=sum(r["review_required"] for r in complete),
                partial=sum(r["outcome"] == "partial" for r in rows),
                rejected=sum(r["outcome"] == "rejected" for r in rows),
                other_failures=sum(r["outcome"] not in ("complete", "partial", "rejected")
                                   for r in rows),
                both_in_band=sum(r["both_in_band"] for r in complete),
                completed_within_20s=sum(r["wall_seconds"] <= 20 for r in complete),
                completed_within_20_loaded_paise=sum(r["within_engine_budget"] for r in complete),
                reported_fallback_turns=sum(t["fallback"] is True for t in turns),
                unknown_fallback_turns=sum(t["fallback"] is None for t in turns),
                shallow_supplied_turns=sum(t["shallow_supplied"] for t in turns),
                wall_p95_seconds=_percentile(walls, .95), hourly_usd=hourly, utilization=UTILIZATION,
                wall_loaded_paise_per_qualified=qualifying_unit,
                wall_loaded_paise_per_complete=unit,
                wall_loaded_paise_per_image=unit / 3 if unit is not None else None,
                rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hourly-usd", type=float, default=1.861)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not isfinite(args.hourly_usd) or args.hourly_usd <= 0:
        parser.error("Invalid port or hourly rate")
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=95,
                          trust_env=False, follow_redirects=False) as client:
            report = replay(client, args.manifest, args.hourly_usd)
    except (OSError, ValueError):
        parser.error("Provide a readable, nonempty JSONL manifest")
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
