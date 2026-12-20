"""Measure the optional wider turn on a running loopback demo using synthetic samples.

python -m eval.temple_benchmark --sample 0,1,2,3 --pid PID_LIST

Runs the Cartesian product in the supplied order. Never writes portraits, session
credentials, identifiers or raw errors. Use the same catalogue and sample order
for replays. Both calls use Economy processing.
"""
import argparse
from collections import Counter
from dataclasses import dataclass, field
from http.client import HTTPException
from itertools import product
import json
import math
from pathlib import Path
import sys
from time import monotonic
from urllib.parse import urlencode

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.monitor import _pictures, _post
from eval.p5_audit import _stats
from eval.release_gate import _declines, _number, _verify


UTILIZATION = .60
STAGES = ("Input and face checks", "Neural turns and studio segmentation",
          "Retry weak turn from verified front", "Portrait verification",
          "Catalogue cutout and fit", "Three frame projections", "Final image verification",
          "Encode three views", "Product regression check")
REJECTIONS = {
    "Identity uncertain with this frame.": "final_identity",
    "Frame fit could not be verified.": "fit",
    "Unexpected changes around the rim.": "rim_fidelity",
    "Side arm did not connect to the rim.": "hinge",
    "Side arm did not reach the detected ear.": "ear_gap",
    "The frame outline appears disconnected.": "rim_continuity",
    "Could not verify two distinct turns.": "turn",
    "Could not preserve facial features.": "portrait_identity",
    "Exceeded the three-view time or cost budget.": "budget",
}


@dataclass
class Attempt:
    status: str = "transport"
    wall: float = 0
    cost: float | None = None
    machine: tuple | None = None
    cached: bool | None = None
    row: dict | None = None
    stages: dict = field(default_factory=dict)
    rejection: list = field(default_factory=list)
    preview: bool = False
    closeups: int = 0


def _attempt(port, sample, pid, wide):
    query = dict(sample=sample, ids=pid, profile="economy")
    if wide:
        query["wide"] = "true"
    result = Attempt()
    start = monotonic()
    try:
        status, data = _post(port, "/api/try?" + urlencode(query))
        result.wall = monotonic() - start
        if status != 200:
            result.status = "http_error"
            return result
        result.status = "invalid_report"
        hourly = _number(data, "projected_usd_per_hour", positive=True)
        fx = _number(data, "inr_per_usd", positive=True)
        rate = hourly * fx / 36
        seconds = _number(data, "total_seconds", positive=True)
        queue = _number(data, "queue_seconds")
        cost = _number(data, "total_paise", positive=True)
        if (not math.isfinite(rate) or abs(cost - seconds * rate) > (1+rate)*.0000051
                or not isinstance(data["hardware"], str) or not data["hardware"].strip()):
            return result
        if data.get("wide", False) is not wide:
            result.status = "wrong_mode"
            return result
        result.cost = cost
        result.machine = data["hardware"], hourly, fx
        row, = data["results"]
        if (data["mode"] != "single" or data["profile"] != "economy"
                or row["pid"] != pid or type(row["passed"]) is not bool):
            return result
        if type(row.get("asset_cached")) is bool:
            result.cached = row["asset_cached"]
        for stage in data["trace"]:
            if stage["stage"] in STAGES:
                result.stages[stage["stage"]] = _number(stage, "seconds")
        if not row["passed"]:
            if not row.get("images"):
                result.status = "rejected"
                result.rejection = [label for text, label in REJECTIONS.items()
                                    if text in row.get("reason", "")] or ["other"]
            return result
        result.status = "verification"
        _verify(row)
        if "Encode three views" not in result.stages:
            return result
        result.status = "jpeg"
        if _pictures(row.pop("images")) is None:
            return result
        result.status = "budget"
        _number(row, "seconds", high=20, positive=True)
        _number(row, "paise", high=20, positive=True)
        if cost > 20 or seconds + queue >= 20 or result.wall >= 20:
            return result
        # A verified portrait triple alone does not enable the preview dialog.
        info = data.get("temples", {}).get(pid, {})
        details = info.get("details")
        if (isinstance(details, list) and len(details) == 2
                and data.get("face", {}).get("angles") == [v["yaw"] for v in row["views"]]):
            result.preview = True
            result.closeups = sum(isinstance(x, str) and bool(x) for x in details)
        result.row = row
        result.status = "delivered"
    except (HTTPException, OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        if not result.wall:
            result.wall = monotonic() - start
    return result


def _total(rows):
    return sum(r.cost for r in rows) if all(r.cost is not None for r in rows) else None


def _tail(rows):
    # Identify costly wall intervals without adding overlapping work twice.
    ordered = sorted((r for r in rows if r.cost is not None), key=lambda r: -r.cost)
    tail = ordered[:math.ceil(.05*len(ordered))]
    if not tail:
        return None
    return dict(count=len(tail), retries=sum(STAGES[2] in r.stages for r in tail),
                catalogue_hits=sum(r.cached is True for r in tail),
                mean_seconds={s: round(sum(r.stages.get(s, 0) for r in tail)/len(tail), 5)
                              for s in STAGES})


def _summary(rows):
    ok = [r for r in rows if r.row]
    total = _total(rows)
    each = total / len(ok) if ok and total is not None else None
    catalogue = {}
    for key, label in ((False, "miss"), (True, "hit"), (None, "unknown")):
        group = [r for r in rows if r.cached is key]
        catalogue[label] = dict(count=len(group), http_seconds=_stats([r.wall for r in group]))
    priced = [r.cost for r in rows if r.cost is not None]
    return dict(
        attempts=len(rows), delivered=len(ok), outcomes=dict(Counter(r.status for r in rows)),
        previews=sum(r.preview for r in ok), reported_closeups=sum(r.closeups for r in ok),
        failed_indices=[i for i, r in enumerate(rows) if not r.row],
        rejections=[dict(index=i, reasons=r.rejection) for i, r in enumerate(rows) if r.rejection],
        local_38_of_40=len(ok) >= 38 if len(rows) == 40 else None,
        under_20s=sum(r.wall < 20 for r in rows),
        over_20p_sets=sum(r.cost is not None and r.cost > 20 for r in rows),
        unpriced=sum(r.cost is None for r in rows),
        http_seconds=_stats([r.wall for r in rows]), delivered_seconds=_stats([r.wall for r in ok]),
        catalogue=catalogue, retries=sum(STAGES[2] in r.stages for r in rows),
        costliest_5pct=_tail(rows), loaded_attempt_paise=_stats([x/UTILIZATION for x in priced]),
        loaded_over_20p=sum(x > 20*UTILIZATION for x in priced),
        marginal_paise_per_delivery=round(each, 5) if each is not None else None,
        loaded_paise_per_delivery=round(each / UTILIZATION, 5) if each is not None else None,
        allocated_marginal_paise_per_image=round(each / 3, 5) if each is not None else None,
        max_attempt_paise=max(priced, default=None))


def _turn(matched, index):
    pairs = [(a.row["views"][index], b.row["views"][index]) for a, b in matched]
    old = [abs(a["yaw"]) for a, _ in pairs]
    new = [abs(b["yaw"]) for _, b in pairs]
    delta = [b-a for a, b in zip(old, new)]
    change = [b["arm_px"]-a["arm_px"] for a, b in pairs]
    return dict(normal_abs_yaw=_stats(old), wide_abs_yaw=_stats(new),
                delta_abs_yaw=_stats(delta), wider=sum(x > 0 for x in delta),
                at_least_two_degrees=sum(x >= 2 for x in delta),
                normal_arm_px=_stats([a["arm_px"] for a, _ in pairs]),
                wide_arm_px=_stats([b["arm_px"] for _, b in pairs]),
                delta_arm_px=_stats(change), larger_arm=sum(n > 0 for n in change),
                wider_and_larger=sum(x > 0 and n > 0 for x, n in zip(delta, change)),
                identity_decreases=sum(b["final_cosine"] < a["final_cosine"] for a, b in pairs),
                min_wide_final_cosine=min((b["final_cosine"] for _, b in pairs), default=None))


def _turns(pairs):
    matched, shown, fallback, missing, declines = [], [], [], [], []
    for i, (normal, wide) in enumerate(pairs):
        if not normal.row or not wide.row:
            continue
        matched.append((normal, wide))
        issues = list(_declines(normal.row, wide.row))
        if issues:
            declines.append(dict(index=i, issues=issues))
        # The UI keeps the original if either turn adds less than two degrees.
        if any(abs(wide.row["views"][k]["yaw"]) < abs(normal.row["views"][k]["yaw"]) + 2
               for k in (1, 2)):
            fallback.append(i)
        elif not normal.preview or not wide.preview:
            missing.append(i)
        else:
            shown.append((normal, wide))
    return dict(right=_turn(matched, 1), left=_turn(matched, 2),
                both_at_least_two_degrees=len(matched)-len(fallback), insufficient_turn_indices=fallback,
                missing_preview_indices=missing, ui_wide_deliveries=len(shown),
                ui_wide_with_both_closeups=sum(b.closeups == 2 for _, b in shown),
                both_arms_larger_and_wider=sum(
                    all(b.row["views"][k]["arm_px"] > a.row["views"][k]["arm_px"] for k in (1, 2))
                    for a, b in shown),
                product_decline_pairs=len(declines), product_declines=declines)


def _impact(normal, extra, uptake):
    # Only a shopper who received the original set can request another render.
    base, added = _total(normal), _total(extra)
    if not extra or base is None or added is None:
        return None
    per_set = base / len(extra) / UTILIZATION
    incremental = added / len(extra) / UTILIZATION
    factor = 100_000_000 / 100  # paise to INR
    return dict(original_deliveries=100_000_000, assumed_wide_request_fraction=uptake,
                base_compute_inr=round(factor * per_set, 2),
                added_compute_inr=round(factor * uptake * incremental, 2),
                combined_compute_inr=round(factor * (per_set + uptake * incremental), 2),
                loaded_paise_per_original_delivery=round(per_set + uptake * incremental, 5),
                loaded_paise_per_extra_request=round(incremental, 5),
                break_even_extra_contribution_inr_per_wide_request=round(incremental / 100, 7))


def measure(port=8776, sample="0", pid="", uptake=.10):
    samples, ids = sample.split(","), pid.split(",")
    if (not 1 <= port <= 65535 or not 0 <= uptake <= 1
            or len(samples)*len(ids) > 40
            or any(len(set(group)) != len(group) for group in (samples, ids))
            or not all(s.isascii() and s.isdigit() for s in samples + ids)):
        raise ValueError("Use at most 40 unique numeric sample/product pairs and uptake in [0, 1].")
    start = monotonic()
    pairs = [(_attempt(port, s, p, False), _attempt(port, s, p, True))
             for s, p in product(samples, ids)]
    elapsed = monotonic() - start
    machines = {r.machine for pair in pairs for r in pair if r.machine}
    if len(machines) > 1:
        raise ValueError("Measured hardware, rate or FX changed during the run.")
    normal, wide = zip(*pairs)
    matched = [(a, b) for a, b in pairs if a.row and b.row]
    extra = [b for a, b in pairs if a.row]
    base, optional = _summary(normal), _summary(wide)
    turns = _turns(pairs)
    shown = turns["ui_wide_deliveries"]
    added_cost = _total(extra)
    return dict(
        scope="Synthetic API samples on a running local server. Startup and browser display excluded. "
              "Serial default then wide for each pair. Second call may reuse product assets. "
              "Visibility is arm mask area, not length or perceived realism. "
              "Local thresholds only. No hidden pairs, live judges, dim replay or conversion evidence.",
        accounting="Each three-JPEG set must pass verification under 20s and cost <=20 paise total. "
                   "The handbook's per-image ceiling is checked conservatively at set level. "
                   "Price includes rejected work. Image means split costs equally. Missing prices "
                   "suppress projections. Added cost is the entire extra call, not the paired difference.",
        utilization=UTILIZATION, samples=len(samples), products=len(ids),
        elapsed_including_validation=round(elapsed, 5),
        serial_deliveries_per_second=round((base["delivered"]+optional["delivered"])/elapsed, 5)
        if elapsed > 0 else None,
        usd_per_hour=next(iter(machines))[1] if machines else None,
        inr_per_usd=next(iter(machines))[2] if machines else None,
        normal=base, wide=optional, matched=len(matched), lost=len(extra)-len(matched),
        regained=optional["delivered"]-len(matched),
        **turns,
        ui_wide_38_of_40=shown >= 38 if len(pairs) == 40 else None,
        ui_wide_per_eligible_request=round(shown / len(extra), 5) if extra else None,
        loaded_paise_per_ui_wide_delivery=round(added_cost / UTILIZATION / shown, 5)
        if shown and added_cost is not None else None,
        paired_http_delta_seconds=_stats([b.wall-a.wall for a, b in matched]),
        paired_marginal_delta_paise=_stats([b.cost-a.cost for a, b in matched]),
        incremental=_summary(extra),
        combined_delivered_seconds=_stats([a.wall+b.wall for a, b in matched]),
        combined_marginal_paise=_stats([a.cost+b.cost for a, b in matched]),
        impact_100m=_impact(normal, extra, uptake))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="0", help="Comma-separated synthetic sample numbers")
    parser.add_argument("--pid", required=True, help="Comma-separated product IDs")
    parser.add_argument("--port", type=int, default=8776)
    parser.add_argument("--uptake", type=float, default=.10, help="Assumed fraction requesting wider turns")
    try:
        report = measure(**vars(parser.parse_args(argv)))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, allow_nan=False, indent=2))
    return int(any(r["unpriced"] or r["over_20p_sets"] or
                   r["delivered"] < (38 if r["attempts"] == 40 else r["attempts"])
                   for r in (report["normal"], report["wide"])))


if __name__ == "__main__":
    raise SystemExit(main())
