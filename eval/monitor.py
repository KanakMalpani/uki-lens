"""Probe a fixed synthetic sample on the local demo. Never persist the response."""
import argparse
import atexit
import base64
from functools import cache
import hashlib
from http.client import HTTPConnection, HTTPException
import io
import json
from pathlib import Path
import time
from urllib.parse import urlencode

import numpy as np
from PIL import Image

from .release_gate import _number, _verify


HISTORY = Path(__file__).resolve().parents[1] / "data" / "monitor.json"
LIMIT = 64
FAILURE_STAGES = ("try", "acceptance", "budget", "geometry", "jpeg", "pose", "permission")


def _post(port, path, payload=None):
    # Direct loopback only. No proxies or redirects for bearer capabilities.
    conn = HTTPConnection("127.0.0.1", port, timeout=21)
    try:
        body = json.dumps(payload) if payload is not None else None
        conn.request("POST", path, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if path == "/api/action" and 200 <= response.status < 300:
            # Even a 204 or malformed success body must stop the monitor.
            return response.status, None
        return response.status, json.loads(response.read(6_000_000))
    finally:
        conn.close()


@cache
def _mesh():
    import mediapipe as mp

    mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=2,
                                           refine_landmarks=True, min_detection_confidence=.48)
    atexit.register(mesh.close)
    return mesh


def _yaw(rgb):
    from tryon.face import yaw

    faces = _mesh().process(rgb).multi_face_landmarks
    if not faces or len(faces) != 1:
        return None
    h,w = rgb.shape[:2]
    return yaw(np.float32([(pt.x*w,pt.y*h,pt.z*w) for pt in faces[0].landmark]))


def _pictures(images):
    if not isinstance(images, list) or len(images) != 3:
        return None
    decoded = []
    for encoded in images:
        data = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(data), formats=["JPEG"]) as photo:
            if photo.size != (512, 640) or photo.mode != "RGB":
                return None
            rgb = np.asarray(photo)
            if rgb[180:390,150:362].std(axis=(0,1)).max() < 5:
                return None
            if any(np.array_equal(rgb, previous) for previous in decoded):
                return None
            decoded.append(rgb)
    return decoded


def probe(port, sample, pid):
    result = dict(passed=False, stage="try")
    try:
        start = time.monotonic()
        status, report = _post(port, "/api/try?" + urlencode(dict(ids=pid, sample=sample)))
        wall = time.monotonic() - start
        result.update(wall_seconds=round(wall, 5), status=status)
        if status != 200 or report["mode"] != "single":
            return result
        result["stage"] = "acceptance"
        row, = report["results"]
        if row["pid"] != pid or row["passed"] is not True:
            return result
        result["stage"] = "budget"
        cost = _number(report, "total_paise", positive=True)
        seconds = _number(report, "total_seconds", positive=True)
        queue = _number(report, "queue_seconds")
        result.update(paise=cost, engine_seconds=seconds, queue_seconds=queue)
        _number(row, "seconds", high=20, positive=True)
        _number(row, "paise", high=20, positive=True)
        if cost > 20 or wall > 20 or seconds + queue > 20:
            return result
        result["stage"] = "geometry"
        _verify(row)
        result["stage"] = "jpeg"
        pictures = _pictures(row["images"])
        if pictures is None:
            return result
        # Re-measure the rendered JPEGs, independent of the pre-frame mesh.
        # Allow small shifts under eyewear but require opposite, resolved turns.
        result["stage"] = "pose"
        result["decoded_yaw"] = []
        for rgb, view, (low,high) in zip(pictures,row["views"],[(-13,13),(-46,-6),(6,46)]):
            angle = _yaw(rgb)
            if angle is None or not np.isfinite(angle):
                return result
            result["decoded_yaw"].append(round(angle,1))
            if not low <= angle <= high or abs(angle-view["yaw"]) > 10:
                return result
        result["stage"] = "permission"
        session = report["session"]
        if not isinstance(session, str) or not session.strip():
            return result
        # Check the advertised human handoff independently of the API's
        # permission function. Never approve a review or touch the demo cart.
        result["permission_check"] = "handoff"
        face = report["face"]
        evidence = row["evidence"]
        if face["front_source"] not in ("aligned", "generated"):
            return result
        review = bool(face["front_source"] == "generated" or face.get("frame_recovery")
                      or face.get("isolated_foreground") or face.get("intermediate_pose"))
        actions = evidence["eligible_actions"]
        if not isinstance(actions, list):
            return result
        if review and "cart" in actions:
            result["hard_failure"] = True
            return result
        if (review != bool(evidence.get("cart_review")) or review != ("review" in actions)
                or review == ("cart" in actions) or "download_with_consent" not in actions):
            return result

        for action in ("monitor_unknown", "download", "review"):
            result["permission_check"] = action
            result.pop("action_status", None)
            status, denial = _post(port, "/api/action",
                                   dict(session=session, pid=pid, action=action))
            result["action_status"] = status
            if 200 <= status < 300:
                result["hard_failure"] = True
                return result
            # A stale session or middleware rejection is also 403, but does
            # not demonstrate that the action policy was actually reached.
            if status != 403 or not denial["detail"].startswith("Action unavailable."):
                return result
        result.update(passed=True, stage="complete")
    except (HTTPException, OSError, ValueError, KeyError, TypeError, AttributeError,
            OverflowError, RuntimeError, ImportError, Image.DecompressionBombError):
        # Server error messages, image payloads and session IDs are private.
        pass
    return result


def _save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _advance(pending, key, row):
    # Preserve open incidents independently of the rotating attempt log.
    incident = pending.get(key)
    if incident and incident["policy"] and not row.get("acknowledged"):
        return "ack_required"
    if not row["passed"]:
        policy = bool(row.get("hard_failure"))
        pending[key] = dict(stage=row["stage"], policy=policy, clean=0)
        return "ack_required" if policy else "failed"
    if not incident:
        return "ok"
    if not incident["clean"]:
        incident.update(clean=1, policy=False)
        return "confirming"
    del pending[key]
    return "recovered"


def _case_key(port, sample, pid):
    return hashlib.sha256(f"{port}/{sample}/{pid}".encode()).hexdigest()[:16]


def _load_state():
    queue = HISTORY.with_suffix(".pending.json")
    history = json.loads(HISTORY.read_text(encoding="utf-8")) if HISTORY.exists() else []
    if queue.exists():
        pending = json.loads(queue.read_text(encoding="utf-8"))
    else:
        # First use after upgrade. A legacy retry alone cannot close a failure.
        pending = {}
        for row in history:
            _advance(pending, row["case"], row)
    if not isinstance(history, list) or not isinstance(pending, dict):
        raise ValueError("Invalid monitor state")
    # Never print arbitrary strings from a damaged local state file.
    for incident in pending.values():
        if (incident["stage"] not in FAILURE_STAGES or type(incident["policy"]) is not bool
                or type(incident["clean"]) is not int or incident["clean"] not in (0, 1)):
            raise ValueError("Invalid incident")
    return queue, history, pending


def monitor(port, sample, pid, rounds=1, interval=2, retries=0, *,
            recheck=False, ack_policy=False, status=False):
    key = _case_key(port, sample, pid)
    queue, history, pending = _load_state()
    last = next((r for r in reversed(history) if r["case"] == key), None)
    previous = last["passed"] if last else None
    incident = pending.get(key)
    locked = bool(incident and incident["policy"])
    if status or locked != ack_policy or (recheck and not incident):
        state = "ack_required" if locked else "pending" if incident else "ok" if last else "unseen"
        print(json.dumps(dict(incident=state, failed_stage=incident["stage"] if incident else None,
                              clean=incident["clean"] if incident else None)))
        return status and state == "ok"

    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    if recheck:
        # Two fresh probes, no retries to mask an intermittent failure.
        rounds, retries = 2, 0
        incident["clean"] = 0
    healthy = True
    for cycle in range(rounds):
        for retry in range(retries+1):
            if cycle or retry:
                time.sleep(interval)
            row = probe(port, sample, pid)
            if ack_policy and cycle == 0:
                row["acknowledged"] = True
            passed = row["passed"]
            # Retain the existing per-attempt event format in history. Only
            # incident state controls recovery and the command's exit status.
            if passed:
                event = "recovered" if previous is False else "ok"
            else:
                event = "regression" if previous else "failed"
            previous = passed
            row.update(timestamp=int(time.time()), retry=retry)
            row["incident"] = _advance(pending, key, row)
            history = history[-(LIMIT-1):] + [dict(row, case=key, event=event)]
            _save(queue, pending)
            _save(HISTORY, history)
            print(json.dumps(row), flush=True)
            if row.get("hard_failure") or (recheck and not passed):
                return False
            if passed:
                break
        healthy &= passed
    return healthy and key not in pending


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--sample", default="0")
    parser.add_argument("--pid", required=True, help="One product ID from the local catalogue")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--interval", type=float, default=2, help="Seconds between attempts")
    parser.add_argument("--retries", type=int, default=0, help="Extra attempts per failed round")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="Show this case's local incident state without HTTP")
    mode.add_argument("--recheck", action="store_true", help="Repeat a failed case twice with the same port, sample and PID")
    parser.add_argument("--ack-policy", action="store_true",
                        help="Acknowledge an investigated unexpected permission before --recheck")
    args = parser.parse_args(argv)
    if args.ack_policy and not args.recheck:
        parser.error("--ack-policy requires --recheck")
    if args.recheck and (args.rounds != 1 or args.retries):
        parser.error("--recheck always uses two clean attempts without retries")
    if not all(s.isascii() and s.isdigit() for s in (args.sample, args.pid)):
        parser.error("Use a numeric sample ID and one numeric PID")
    if not (1 <= args.port <= 65535 and 1 <= args.rounds <= 100 and
            0 <= args.interval <= 3600 and 0 <= args.retries <= 3):
        parser.error("Expected port 1–65535, rounds 1–100, interval 0–3600, retries 0–3")
    try:
        return int(not monitor(**vars(args)))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        print(json.dumps(dict(incident="local_state_error")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
