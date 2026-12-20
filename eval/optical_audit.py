"""Compare optical regressions on matched accepted triples without identifying cases."""
import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.compare import compare, read
from tryon.evaluation import _finite


def _declines(deltas):
    drops = [d for d in deltas if d > 0]
    return dict(matched=len(deltas), degraded=len(drops),
                worst_degradation=round(max(drops, default=0), 6) if deltas else None)


def _crossings(values, fails):
    flags = [(fails(a), fails(b)) for a, b in values]
    return dict(matched=len(flags), before=sum(a for a, _ in flags),
                after=sum(b for _, b in flags), newly_failed=sum(not a and b for a, b in flags))


def _view_audit(pairs, target):
    def measured(field):
        return [(a[field], b[field]) for a, b in pairs
                if _finite(a.get(field)) and _finite(b.get(field))
                and (field != "ear_gap_px" or a.get("ear_contact") == b.get("ear_contact") == "ear")]

    report = {field: _declines([a - b for a, b in measured(field)])
              for field in ("rim_connected", "rim_visible", "final_cosine", "portrait_cosine")}
    yaw = measured("yaw")
    report["yaw_error_deg"] = _declines([abs(b - target) - abs(a - target) for a, b in yaw])
    if target:
        report["weak_turn"] = _crossings(yaw, lambda y: abs(y) < 17)
        report["detached_hinge"] = _crossings(measured("hinge_overlap_px"), lambda n: n < 1)
        report["short_arm"] = _crossings(measured("arm_px"), lambda n: n < 12)
        report["ear_gap_over_3px"] = _crossings(measured("ear_gap_px"), lambda gap: gap > 3)
    return report


def audit(before, after):
    summary = compare(before, after)
    triples = [(row["views"], after[key]["views"]) for key, row in before.items()
               if row["passed"] and after[key]["passed"]
               and len(row.get("views", [])) == len(after[key].get("views", [])) == 3]
    counts = {key: value for key, value in summary.items() if key != "paired_quality"}
    counts["accepted_triples"] = len(triples)
    counts["by_view"] = {
        name: _view_audit([(a[i], b[i]) for a, b in triples], target)
        for i, (name, target) in enumerate((("front", 0), ("right", -24), ("left", 24)))
    }
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(read(args.before), read(args.after)), indent=2, allow_nan=False))
