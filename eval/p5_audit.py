"""Compare single-selfie pairs.jsonl logs without rerunning inference.

Example: python eval/p5_audit.py --pair data/final-d data/release-d
Repeat --pair to pool disjoint groups. Pass startup times printed by run.py
in the same order with --startup BEFORE_S AFTER_S for each group.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def _number(x, positive=False):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0 or (positive and not x):
        raise ValueError("Invalid measurement")
    return x


def _read(path):
    path = Path(path)
    rows = {}
    with (path / "pairs.jsonl" if path.is_dir() else path).open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                rec = json.loads(line)
                key = rec["face"], rec["pid"], rec["dim"]
                run = rec["result"]
                row, = run["results"]
                if (not all(isinstance(k, str) and k.strip() for k in key[:2])
                        or type(key[2]) is not bool or key in rows or run["mode"] != "single"
                        or row["pid"] != key[1] or type(row["passed"]) is not bool):
                    raise ValueError
                hourly = _number(run["projected_usd_per_hour"], True)
                fx = _number(run["inr_per_usd"], True)
                seconds = _number(run["total_seconds"], True)
                cost = _number(run["total_paise"], True)
                rate = hourly * fx / 36
                # The engine independently rounds time and price to five decimals.
                if abs(cost - seconds * rate) > (1 + rate) * .0000051:
                    raise ValueError
                stages = [s["stage"] for s in run["trace"]]
                if not stages or stages[0] != "Input and face checks":
                    raise ValueError
                encoded = stages[-1] == "Encode three views" or stages[-2:] == [
                    "Encode three views", "Product regression check"]
                if row["passed"] and (not encoded or row["reason"]
                                      or not isinstance(row["views"], list) or len(row["views"]) != 3
                                      or not all(isinstance(v, dict) for v in row["views"])):
                    raise ValueError
                rows[key] = dict(passed=row["passed"], price=cost,
                                 wall=round(seconds + _number(run["queue_seconds"]), 5),
                                 machine=(run["hardware"], hourly, fx),
                                 recovered="frame_recovery" in run["face"],
                                 retry="Retry weak turn from verified front" in stages,
                                 cached=row.get("asset_cached") is True)
            except (KeyError, IndexError, TypeError, ValueError, OverflowError):
                raise ValueError(f"Invalid single-pair measurement on line {i}") from None
    if not rows:
        raise ValueError("Empty replay")
    return rows


def _stats(values):
    if not values:
        return None
    data = sorted(values)
    pos = (len(data) - 1) * .95
    lo = int(pos)
    p95 = data[lo] + (data[math.ceil(pos)] - data[lo]) * (pos - lo)
    return dict(p50=round(median(data), 5), p95=round(p95, 5), maximum=round(data[-1], 5))


def _economics(paise, utilization, cart_lift_pp, conversion, contribution):
    # One completed three-view set is one exposure. Scale compute, including
    # rejected attempts, to the same number of exposures as the cart metric.
    exposures = 100_000_000
    compute = paise * exposures / 100
    result = dict(completed_sets=exposures,
                  busy_compute_floor_inr=round(compute * utilization, 2),
                  loaded_compute_inr=round(compute, 2),
                  break_even_incremental_contribution_inr_per_set=round(paise / 100, 7))
    if contribution is not None:
        result["break_even_extra_orders"] = math.ceil(compute / contribution)
        if conversion:
            result["break_even_cart_lift_pp"] = round(paise / (contribution * conversion), 7)
    if cart_lift_pp is not None and conversion is not None and contribution is not None:
        orders = exposures * cart_lift_pp / 100 * conversion
        result.update(incremental_orders=round(orders, 2),
                      incremental_contribution_inr=round(orders * contribution, 2),
                      contribution_less_compute_inr=round(orders * contribution - compute, 2))
    return result


def _summary(rows, utilization, startup, scenario):
    ok = [r for r in rows if r["passed"]]
    loaded = [r["price"] / utilization for r in rows]
    per_set = sum(loaded) / len(ok) if ok else None
    hardware, hourly, fx = rows[0]["machine"]
    result = dict(attempts=len(rows), completed=len(ok), hardware=hardware,
                  usd_per_hour=hourly, inr_per_usd=fx,
                  complete_under_20s=sum(r["wall"] < 20 for r in ok),
                  all_seconds=_stats([r["wall"] for r in rows]),
                  completed_seconds=_stats([r["wall"] for r in ok]),
                  catalogue_hits=sum(r["cached"] for r in rows),
                  verified_frame_recoveries=sum(r["recovered"] for r in rows),
                  turn_retries=sum(r["retry"] for r in rows),
                  marginal_over_20p=sum(r["price"] > 20 for r in rows),
                  loaded_over_20p=sum(p > 20 for p in loaded),
                  loaded_paise_per_attempt=_stats(loaded),
                  loaded_paise_per_completion=round(per_set, 5) if ok else None,
                  economics_100m=_economics(per_set, utilization, **scenario) if ok else None,
                  startup_seconds=startup)
    if startup is not None and ok:
        extra = startup * hourly * fx / 36 / utilization
        result["loaded_paise_per_completion_with_replay_startup"] = round(per_set + extra / len(ok), 5)
    return result


def audit(pairs, utilization=.60, startup=None, *, cart_lift_pp=None, conversion=None, contribution=None):
    if not pairs or _number(utilization, True) > 1:
        raise ValueError("Supply at least one replay pair and utilization in (0, 1]")
    if startup is not None and len(startup) != len(pairs):
        raise ValueError("Supply one startup pair per replay pair or omit all")
    if cart_lift_pp is not None and not -100 <= cart_lift_pp <= 100:
        raise ValueError("Expected absolute cart lift in percentage points")
    if conversion is not None and _number(conversion) > 1:
        raise ValueError("Expected conversion in [0, 1]")
    if contribution is not None:
        _number(contribution, True)
    scenario = dict(cart_lift_pp=cart_lift_pp, conversion=conversion, contribution=contribution)
    before, after, groups = {}, {}, []
    for old, new in pairs:
        a, b = _read(old), _read(new)
        if a.keys() != b.keys() or not before.keys().isdisjoint(a):
            raise ValueError("Expected matched cases and disjoint groups")
        groups.append(dict(attempts=len(a), **{
            name: sum(r["passed"] and r["wall"] < 20 for r in side.values())
            for name, side in (("before", a), ("after", b))}))
        before.update(a)
        after.update(b)
    if len({r["machine"] for side in (before, after) for r in side.values()}) != 1:
        raise ValueError("Expected the same machine, rate and FX assumptions")
    common = [k for k in before if before[k]["passed"] and after[k]["passed"]]
    report = dict(
        scope="Warm engine, queued input through encoding. Excludes HTTP, file I/O outside engine "
              "and startup unless separately shown. Costs include rejected work and idle capacity. "
              "100M assumes unchanged mix and prices, excluding startup and non-compute costs. "
              "Floor assumes 100% utilization. Scenario assumes one cart opportunity per completed "
              "set and zero offset from incumbent costs. Cart lift is absolute percentage points, "
              "conversion a fraction of incremental carts and contribution INR per extra order.",
        utilization=utilization, scenario=scenario, complete_under_20s_by_group=groups,
        matched_completions=len(common),
        regained=sum(r["passed"] for r in after.values()) - len(common),
        lost=sum(r["passed"] for r in before.values()) - len(common),
        paired_delta_seconds=_stats([after[k]["wall"] - before[k]["wall"] for k in common]))
    for i, (name, side) in enumerate((("before", before), ("after", after))):
        seconds = sum(_number(p[i]) for p in startup) if startup is not None else None
        report[name] = _summary(list(side.values()), utilization, seconds, scenario)
        report[name]["matched_seconds"] = _stats([side[k]["wall"] for k in common])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", required=True, metavar=("BEFORE", "AFTER"))
    parser.add_argument("--startup", nargs=2, action="append", type=float, metavar=("BEFORE_S", "AFTER_S"))
    parser.add_argument("--utilization", type=float, default=.60)
    parser.add_argument("--cart-lift-pp", type=float, help="Change in try-on to cart, percentage points")
    parser.add_argument("--conversion", type=float, help="Order conversion per incremental cart, 0 to 1")
    parser.add_argument("--contribution", type=float, help="INR contribution per incremental order before compute")
    args = parser.parse_args()
    try:
        report = audit(args.pair, args.utilization, args.startup, cart_lift_pp=args.cart_lift_pp,
                       conversion=args.conversion, contribution=args.contribution)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
