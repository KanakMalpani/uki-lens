"""Track solid-rim contrast on the same views and require both strict release gates."""
import argparse
import json

from .release_gate import _read, release_gate


def _views(path, side):
    return {(key, index): view["rim_visible"]
            for key, (_, row) in _read(path, side).items() if row["passed"]
            for index, view in enumerate(row["views"])}


def _drops(before, after):
    return {k for k in before.keys() & after.keys() if after[k] < before[k]}


def _compare(original, previous, candidate):
    a, b, c = _views(original, "before"), _views(previous, "before"), _views(candidate, "after")
    old = _drops(a, b)
    retained = old & c.keys()
    recovered = {k for k in retained if c[k] >= a[k]}
    return dict(historical_paired_views=len(a.keys() & b.keys()),
                old_drops=len(old), retained_old_drop_views=len(retained),
                recovered_to_original=len(recovered), still_below_original=len(retained-recovered),
                missing_old_drop_views=len(old-retained),
                retained_vs_original=len(a.keys() & c.keys()),
                retained_vs_previous=len(b.keys() & c.keys()),
                declines_vs_original=len(_drops(a, c)),
                new_declines_vs_previous=len(_drops(b, c)))


def audit(groups):
    if len(groups) != 3 or any(len(g) != 3 for g in groups):
        return dict(passed=False, error="Supply three groups of original, previous and candidate runs.")
    try:
        gates = {label: release_gate([(g[index], g[2]) for g in groups])
                 for index, label in enumerate(("original", "previous"))}
        for label, gate in gates.items():
            for group in gate["groups"]:
                if "error" in group:
                    return dict(passed=False, baseline=label, group=group["group"], error=group["error"])
        rows = [_compare(*g) for g in groups]
    except (OSError, ValueError, AttributeError, OverflowError, TypeError):
        return dict(passed=False, error="Invalid or unreadable replay.")
    totals = {key: sum(row[key] for row in rows) for key in rows[0]}
    results = []
    for i, row in enumerate(rows):
        checks = {label: gate["groups"][i] for label, gate in gates.items()}
        results.append(dict(group=i+1, **row, gates=checks))
    return dict(passed=all(g["passed"] for g in gates.values()), totals=totals, groups=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", nargs=3, metavar=("ORIGINAL", "PREVIOUS", "CANDIDATE"),
                        help="Replay directories or pairs.jsonl files. Repeat exactly three times.")
    result = audit(parser.parse_args(argv).group or [])
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
