"""Check three frozen single-selfie baselines against full pairs.jsonl replays."""

import argparse
import json
import math
from pathlib import Path


VIEWS = (("front", -9, 9), ("right", -40, -10), ("left", 10, 40))
RIM = {"rim_color_match": .97, "rim_visible": .60, "rim_connected": .85}


def _require(condition, field):
    if not condition:
        raise ValueError(field)


def _number(record, field, low=0, high=math.inf, *, positive=False):
    value = record.get(field)
    _require(type(value) in (int, float) and low <= value <= high and math.isfinite(value)
             and (not positive or value > 0), field)
    return value


def _verify(row):
    """Recheck the exported verify.py evidence, independent of the passed flag."""
    _require(row.get("reason") == "", "rejection reason on accepted result")
    _require(type(row.get("temple_texture")) is bool, "temple_texture")
    fit = row.get("fit")
    _require(isinstance(fit, dict) and fit.get("source") in ("catalog", "assumed"), "fit.source")
    _number(fit, "width_mm", positive=True)
    ratio = _number(fit, "ratio", positive=True)
    views = row.get("views")
    _require(isinstance(views, list) and len(views) == 3, "expected three views")
    for (name, low, high), view in zip(VIEWS, views):
        try:
            _require(isinstance(view, dict), "missing view")
            _number(view, "yaw", low, high)
            _number(view, "portrait_cosine", .48, 1)
            _number(view, "final_cosine", .363, 1)
            _require(view.get("pupils_inside") is True, "pupils_inside")
            _number(view, "outside_changes", 0, 0)
            _number(view, "normalized_width_px", positive=True)
            _number(view, "bridge_offset_px")
            width = _number(view, "width_ratio", positive=True)
            _require(abs(width - ratio) <= .12 + 1e-12, "width_ratio")
            for metric, minimum in RIM.items():
                _number(view, metric, minimum, 1)
            _require(type(view.get("tinted")) is bool and view["tinted"] == views[0]["tinted"], "tinted")
            if name != "front":
                _number(view, "arm_px", 12)
                _number(view, "hinge_overlap_px", 1)
                contact = view.get("ear_contact")
                _require(contact in ("ear", "hair", "estimated"), "ear_contact")
                if contact == "ear":
                    _number(view, "ear_gap_px", 0, 3)
        except ValueError as error:
            raise ValueError(f"{name}.{error}") from None


def _read(path, side):
    path = Path(path)
    rows = {}
    with (path / "pairs.jsonl" if path.is_dir() else path).open(encoding="utf-8") as stream:
        for line, text in enumerate(stream, 1):
            try:
                record = json.loads(text)
                face, pid, dim = record["face"], record["pid"], record["dim"]
                _require(isinstance(face, str) and face.strip() and isinstance(pid, str)
                         and pid.strip() and type(dim) is bool, "invalid case key")
                key = face, pid, dim
                _require(key not in rows, "duplicate case")
                run = record["result"]
                results = run["results"]
                _require(run.get("mode") == "single" and isinstance(results, list)
                         and len(results) == 1, "expected one single-selfie result")
                row = results[0]
                _require(isinstance(row, dict) and row.get("pid") == pid
                         and type(row.get("passed")) is bool, "invalid result PID or verdict")
                for obj, name in ((row, "seconds"), (row, "paise"),
                                  (run, "total_seconds"), (run, "total_paise")):
                    _number(obj, name, high=20 if side == "after" else math.inf, positive=True)
                if row["passed"]:
                    _verify(row)
                rows[key] = line, row
            except (KeyError, TypeError, OverflowError, json.JSONDecodeError, RecursionError):
                raise ValueError(f"{side} line {line} malformed evaluation") from None
            except ValueError as error:
                raise ValueError(f"{side} line {line} invalid or out of bounds: {error}") from None
    _require(len(rows) == 40 and len({k[0] for k in rows}) == len({k[1] for k in rows}) == 40,
             f"{side} requires 40 distinct faces and 40 distinct products")
    _require(sum(k[2] for k in rows) == 20, f"{side} requires 20 dim cases")
    return rows


def _declines(old, new):
    if old["temple_texture"] and not new["temple_texture"]:
        yield "temple_texture lost"
    if old["fit"]["source"] == "catalog" and (
            new["fit"]["source"] != "catalog" or old["fit"]["width_mm"] != new["fit"]["width_mm"]):
        yield "catalogue width lost or changed"
    for (name, _, _), a, b in zip(VIEWS, old["views"], new["views"]):
        if a["tinted"] != b["tinted"]:
            yield f"{name}.tinted changed"
        for metric in RIM:
            if b[metric] < a[metric]:
                yield f"{name}.{metric} {a[metric]} -> {b[metric]}"
        if name != "front" and a["ear_contact"] != "estimated" and b["ear_contact"] == "estimated":
            yield f"{name}.ear_contact evidence lost"


def _group(before, after, seen):
    _require(before.keys() == after.keys(), "replay case keys differ from baseline")
    _require(seen.isdisjoint(before), "case overlap with another group")
    seen.update(before)
    lost, declines = [], []
    previous = completed = recovered = 0
    for key, (line, row) in after.items():
        old = before[key][1]
        previous += old["passed"]
        completed += row["passed"]
        if not old["passed"]:
            recovered += row["passed"]
        elif not row["passed"]:
            lost.append(line)
        else:
            declines.extend(f"line {line} {issue}" for issue in _declines(old, row))
    return dict(previous=previous, completed=completed, recovered=recovered,
                lost_lines=lost, product_declines=declines,
                passed=completed >= 38 and not lost and not declines)


def release_gate(pairs):
    if len(pairs) != 3:
        return dict(passed=False, error="Expected three --pair BEFORE AFTER arguments")
    groups, seen = [], set()
    for index, (before, after) in enumerate(pairs, 1):
        try:
            result = _group(_read(before, "before"), _read(after, "after"), seen)
        except (OSError, UnicodeError):
            result = dict(passed=False, error="Cannot read UTF-8 pairs.jsonl")
        except ValueError as error:
            result = dict(passed=False, error=str(error))
        groups.append(dict(group=index, **result))
    return dict(passed=all(g["passed"] for g in groups), required_per_group=38, groups=groups)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", metavar=("BEFORE", "AFTER"),
                        help="Directories or JSONL files. Repeat for all three groups.")
    report = release_gate(parser.parse_args(argv).pair or [])
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
