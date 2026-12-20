"""Project warm serial engine capacity from one or more evaluation pairs.jsonl files."""

import argparse
import json
import math
from pathlib import Path


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def attempts(path, index):
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                run = json.loads(line)["result"]
                rows = run["results"]
                if run.get("mode", "single") != "single" or not isinstance(rows, list) or len(rows) > 1:
                    raise ValueError
                passed = rows[0]["passed"] if rows else False
                if not isinstance(passed, bool):
                    raise ValueError
                if passed:
                    views = rows[0]["views"]
                    if not isinstance(views, list) or len(views) != 3 or not all(isinstance(v, dict) for v in views):
                        raise ValueError
                # Session totals exclude queue time and include all work, even on rejection.
                seconds, paise = run["total_seconds"], run["total_paise"]
                if not positive(seconds) or not positive(paise):
                    raise ValueError
            except (KeyError, TypeError, ValueError, OverflowError):
                raise ValueError(f"Invalid evaluation in manifest {index}, line {line_no}") from None
            yield passed, seconds, paise


def capacity(paths, sets_per_day, utilization=.60):
    if type(sets_per_day) is not int or sets_per_day <= 0:
        raise ValueError("Expected a positive integer daily target.")
    if not positive(utilization) or utilization > 1:
        raise ValueError("Utilization must be greater than zero and at most one.")

    total = accepted = 0
    seconds = paise = 0.0
    for index, path in enumerate(paths, 1):
        previous = total
        for passed, duration, cost in attempts(path, index):
            total += 1
            accepted += passed
            seconds += duration
            paise += cost
        if total == previous:
            raise ValueError(f"Empty manifest {index}")
    if not total:
        raise ValueError("Supply at least one evaluation manifest.")

    report = dict(
        assumptions="Warm serial engines, one selfie and one SKU per attempt. Same failure mix and "
                    "manifest compute prices at scale. Uniform demand, no startup or queue time. "
                    "Daily projection uses fractional workers. Whole fleet runs 24 hours.",
        total=total, accepted=accepted, sets_per_day=sets_per_day, utilization=utilization,
        busy_seconds_per_accepted=None, busy_paise_per_accepted=None, projected_paise_per_accepted=None,
        equivalent_workers=None, whole_workers=None, projected_compute_inr_per_day=None,
        whole_fleet_inr_per_day=None,
    )
    if accepted:
        workers = seconds * sets_per_day / (accepted * 86400 * utilization)
        loaded = paise / accepted / utilization
        report.update(
            busy_seconds_per_accepted=round(seconds / accepted, 6),
            busy_paise_per_accepted=round(paise / accepted, 6),
            projected_paise_per_accepted=round(loaded, 6),
            equivalent_workers=round(workers, 6), whole_workers=math.ceil(workers),
            projected_compute_inr_per_day=round(loaded * sets_per_day / 100, 2),
            whole_fleet_inr_per_day=round(math.ceil(workers) * 86400 * paise / seconds / 100, 2),
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--sets-per-day", type=int, required=True, help="Target accepted three-view sets per day")
    parser.add_argument("--utilization", type=float, default=.60, help="Busy fraction per worker (default 0.60)")
    args = parser.parse_args()
    try:
        print(json.dumps(capacity(args.manifests, args.sets_per_day, args.utilization), indent=2, allow_nan=False))
    except (OSError, UnicodeError):
        parser.error("Cannot read evaluation manifest as UTF-8.")
    except ValueError as error:
        parser.error(str(error))
