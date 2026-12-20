"""Probe the local Economy preview, rechecking the oldest open case first.

python -m eval.temple_watch --sample 3 --pid 900000002 --cycles 3 --interval 2
python -m eval.temple_watch --recheck --cycles 2

Use one watcher per port and keep synthetic sample ordering fixed across restarts.
Only numeric case keys and incident state persist. No portraits or action sessions.
"""
import argparse
import json
import math
import re
import time

from . import monitor, temple_benchmark as bench


LIMIT = 40
CASE = re.compile(r"(?:0|[1-9][0-9]{0,8})/[0-9]{1,12}")
STAGES = {"original", "wide", "fallback", "closeups"}


def _pending(path):
    if not path.exists():
        return {}
    pending = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(pending, dict) or len(pending) > LIMIT:
        raise ValueError("Invalid queue")
    for key, item in pending.items():
        if (not CASE.fullmatch(key) or not isinstance(item, dict)
                or set(item) != {"stage", "clean", "policy"} or item["policy"] is not False
                or item["stage"] not in STAGES or type(item["clean"]) is not int
                or item["clean"] not in (0, 1)):
            raise ValueError("Invalid case")
    return pending


def _probe(port, key):
    sample, pid = key.split("/")
    evidence, attempts = {}, []
    for label in ("original", "wide"):
        result = bench._attempt(port, sample, pid, label == "wide")
        evidence[label] = dict(seconds=round(result.wall, 4), paise=result.cost)
        if not result.row:
            return label, result.rejection or result.status, evidence
        if not result.preview:
            return label, "missing_preview", evidence
        attempts.append(result)
    original, wide = attempts
    pair = bench._turns([(original, wide)])
    evidence["gain_degrees"] = {
        name: round(abs(wide.row["views"][i]["yaw"])-abs(original.row["views"][i]["yaw"]), 3)
        for i, name in enumerate(("right", "left"), 1)}
    if not pair["ui_wide_deliveries"]:
        return "fallback", "insufficient_turn", evidence
    if not pair["ui_wide_with_both_closeups"]:
        return "closeups", "missing_detail", evidence
    return "complete", "delivered", evidence


def watch(port, target, cycles, interval, status):
    path = monitor.HISTORY.with_name(f"temple-watch-{port}.json")
    pending = _pending(path)
    if status or not (target or pending):
        print(json.dumps(dict(pending=pending)))
        return not pending
    path.parent.mkdir(parents=True, exist_ok=True)
    for cycle in range(cycles):
        if not (target or pending):
            break
        if cycle:
            time.sleep(interval)
        # A persistent failure cannot starve either a new target or another
        # incident. Never drop an open case to make room for a new one.
        oldest = next(iter(pending), None)
        for key in dict.fromkeys([oldest, target]):
            if not key:
                continue
            if key not in pending and len(pending) >= LIMIT:
                print(json.dumps(dict(event="queue_full", pending=len(pending))))
                return False
            stage, reason, evidence = _probe(port, key)
            previous = pending.get(key)
            event = monitor._advance(pending, key, dict(passed=stage == "complete", stage=stage))
            if previous and event == "failed":
                event = "still_failing"
            if key in pending:
                pending[key] = pending.pop(key)
            monitor._save(path, pending)
            print(json.dumps(dict(case=key, cycle=cycle+1, event=event, stage=stage,
                                  reason=reason, pending=len(pending), **evidence)), flush=True)
    return not pending


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pid", help="One catalogue ID")
    mode.add_argument("--recheck", action="store_true", help="Only replay pending cases")
    mode.add_argument("--status", action="store_true", help="Read pending state without HTTP")
    parser.add_argument("--sample", help="Synthetic sample number, defaults to 0")
    parser.add_argument("--port", type=int, default=8776)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--interval", type=float, default=2)
    args = parser.parse_args(argv)
    key = None
    if args.pid is not None:
        key = f"{args.sample if args.sample is not None else '0'}/{args.pid}"
        if not CASE.fullmatch(key):
            parser.error("Use one numeric synthetic sample and one numeric product ID.")
    elif args.sample is not None:
        parser.error("--sample requires --pid")
    if (not 1 <= args.port <= 65535 or not 1 <= args.cycles <= 100
            or not math.isfinite(args.interval) or not 0 <= args.interval <= 3600):
        parser.error("Expected a valid port, 1–100 cycles and 0–3600 seconds between cycles.")
    try:
        return int(not watch(args.port, key, args.cycles, args.interval, args.status))
    except (OSError, ValueError, TypeError):
        parser.error("Unable to use local watch state. Check the queue before retrying.")


if __name__ == "__main__":
    raise SystemExit(main())
