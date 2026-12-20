"""Pair-level regression report. No image data or identifying filenames in stdout."""
import argparse
import json
import sys
from pathlib import Path

# Support the documented direct invocation from any working directory.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tryon.evaluation import quality_summary


def read(path):
    rows = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        record = json.loads(line)
        key = (record["face"],record["pid"],record["dim"])
        if key in rows:
            raise ValueError("Repeated case in input")
        results = record.get("result", {}).get("results")
        if not isinstance(results, list) or len(results)!=1:
            raise ValueError(f"Expected one measured result on line {number}. Replay missing results first.")
        rows[key] = results[0]
    return rows


def compare(before, after):
    if not before or before.keys()!=after.keys():
        raise ValueError("Replay the same nonempty manifest before comparing.")
    regained = sum(not a["passed"] and after[k]["passed"] for k,a in before.items())
    lost = sum(a["passed"] and not after[k]["passed"] for k,a in before.items())
    previous, current = list(before.values()), [after[k] for k in before]
    return dict(cases=len(before), recovered=regained, regressed=lost,
                previous=sum(a["passed"] for a in before.values()),
                current=sum(a["passed"] for a in after.values()),
                paired_quality=dict(before=quality_summary(previous, current),
                                    after=quality_summary(current, previous)),
                above_budget=sum(a["seconds"]>20 or a["paise"]>20 for a in after.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before",type=Path)
    parser.add_argument("after",type=Path)
    args = parser.parse_args()
    report = compare(read(args.before),read(args.after))
    print(json.dumps(report,indent=2))
    raise SystemExit(int(bool(report["regressed"] or report["above_budget"])))
