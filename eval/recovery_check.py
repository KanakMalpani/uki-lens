"""Gate a local deployment on a fixed set of synthetic Standard probes.

python -m eval.recovery_check --case 0 123 --case 1 456
Repeat with --after-repair only after fixing the fault. For a policy incident,
investigate first and use eval.monitor --pid PID --sample SAMPLE --recheck
--ack-policy on that case and port before resuming. Use one monitor process
per checkout and keep sample ordering fixed. Output case numbers are 1-based.
"""
import argparse
import hashlib
import json
import re

from . import monitor


def _emit(**fields):
    print(json.dumps(fields), flush=True)


def check(port, cases, interval, after_repair):
    keys = [monitor._case_key(port, *case) for case in cases]
    digest = hashlib.sha256("".join(sorted(keys)).encode()).hexdigest()
    hold = monitor.HISTORY.with_suffix(".hold.json")
    _, _, pending = monitor._load_state()
    held = hold.exists()
    if held and json.loads(hold.read_text(encoding="utf-8")) != digest:
        _emit(passed=False, action="restore_original_cases_and_port")
        return False

    failed = [i for i, key in enumerate(keys) if key in pending]
    locked = [i for i in failed if pending[keys[i]]["policy"]]
    if locked or ((held or failed) and not after_repair):
        _emit(passed=False, action="investigate_policy" if locked else "repair_then_run_after_repair",
              cases=[i + 1 for i in locked or failed])
        return False
    if after_repair and not (held or failed):
        _emit(passed=False, action="no_incident_run_normal_check")
        return False

    # Pin the entire set before HTTP. Even an interruption between clearing
    # the last incident and testing the other cases must leave a release hold.
    hold.parent.mkdir(parents=True, exist_ok=True)
    monitor._save(hold, digest)
    for phase, indices in (("recheck", failed), ("full", range(len(cases)))):
        for i in indices:
            _emit(phase=phase, case=i + 1)
            if not monitor.monitor(port, *cases[i], interval=interval, recheck=phase == "recheck"):
                incident = monitor._load_state()[2][keys[i]]
                _emit(passed=False, phase=phase, case=i + 1, failed_stage=incident["stage"],
                      action="investigate_policy" if incident["policy"] else "repair_then_run_after_repair")
                return False
    hold.unlink()
    _emit(passed=True, rechecked=len(failed), full_passes=len(cases),
          action="recovered" if after_repair else "healthy")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=2, action="append", metavar=("SAMPLE", "PID"), required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--interval", type=float, default=2, help="Seconds between confirmation probes")
    parser.add_argument("--after-repair", action="store_true")
    args = parser.parse_args(argv)
    cases = list(map(tuple, args.case))
    if not (1 <= args.port <= 65535 and 0 <= args.interval <= 3600):
        parser.error("Expected a valid port and an interval of 0 to 3600 seconds")
    if len(cases) > 40 or len(set(cases)) != len(cases) or any(
            not re.fullmatch(r"0|[1-9][0-9]{0,8}", sample) or not re.fullmatch(r"[0-9]{1,12}", pid)
            for sample, pid in cases):
        parser.error("Supply up to 40 distinct numeric sample and product pairs")
    try:
        return int(not check(args.port, cases, args.interval, args.after_repair))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        _emit(passed=False, action="inspect_local_monitor_state")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
