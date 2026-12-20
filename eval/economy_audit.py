"""Compare fixed single-frame replays or account for separate three-frame requests.

Repeat --pair BASELINE ECONOMY for disjoint groups. Only the complete three
groups can qualify. A zero exit code requires the release gate, 38 deliveries
under 20 seconds per group, no identity declines or new weak turns, and a
loaded mean below seven paise per delivery. Candidates must use economy mode.
Use --batch RUN [RUN ...] for a separate descriptive audit of raw three-product
requests, where zero means valid records only. Each argument is a JSONL file
or run directory.
"""
import argparse
import json
import math
import sys
from decimal import Decimal
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import optical_audit, p5_audit, release_gate


UTILIZATION = .60
SCOPE = ("Warm engine compute projected at the recorded hourly and FX rates. "
         "Per-delivery means charge all requests including failures. Hits and tails use "
         "individual accepted sets without reallocating failures. Queue time is latency "
         "only. Excludes startup, HTTP, storage, transfer and support.")


def _manifest(path):
    path = Path(path)
    return path / "pairs.jsonl" if path.is_dir() else path


def _costs(request_prices, accepted_prices):
    """Keep strict threshold comparisons independent of display rounding."""
    total = sum(Decimal(str(price)) for price in request_prices)
    delivered = len(accepted_prices)
    prices = [Decimal(str(price)) for price in accepted_prices]
    result = {}
    for label, utilization in (("marginal", 1), ("loaded", UTILIZATION)):
        divisor = Decimal(str(utilization))
        result[label] = dict(
            paise_per_delivery=round(float(total / (delivered * divisor)), 5) if delivered else None,
            accepted_paise=p5_audit._stats([float(price / divisor) for price in prices]),
            **{f"under_{limit}p": dict(
                accepted_sets=sum(price < limit * divisor for price in prices),
                mean_including_failures=bool(delivered and total < delivered * limit * divisor))
               for limit in (6, 7)})
    return result


def audit(pairs):
    summary = p5_audit.audit(pairs, utilization=UTILIZATION)
    gate = release_gate.release_gate(pairs)
    sides = []
    report = dict(scope=SCOPE, utilization=UTILIZATION, release_gate=gate,
                  matched_completions=summary["matched_completions"],
                  lost=summary["lost"], regained=summary["regained"],
                  paired_delta_seconds=summary["paired_delta_seconds"],
                  complete_under_20s_by_group=summary["complete_under_20s_by_group"])
    for index, name in enumerate(("before", "after")):
        rows, prices, accepted = {}, [], []
        for pair in pairs:
            # p5_audit already validated the pair keys, prices and encode traces.
            with _manifest(pair[index]).open(encoding="utf-8") as stream:
                for line in stream:
                    case = json.loads(line)
                    run = case["result"]
                    if name == "after" and run.get("profile") != "economy":
                        raise ValueError("Expected an economy candidate")
                    row, = run["results"]
                    rows[case["face"], case["pid"], case["dim"]] = row
                    prices.append(run["total_paise"])
                    if row["passed"]:
                        release_gate._verify(row)
                        accepted.append(run["total_paise"])
        sides.append(rows)
        fields = ("attempts", "completed", "complete_under_20s", "catalogue_hits",
                  "all_seconds", "completed_seconds", "matched_seconds", "usd_per_hour", "inr_per_usd")
        report[name] = {k: summary[name][k] for k in fields}
        report[name].update(_costs(prices, accepted))
    optical = optical_audit.audit(*sides)
    report["by_view"] = optical["by_view"]
    report["identity_declines"] = sum(view[field]["degraded"] for view in optical["by_view"].values()
                                      for field in ("portrait_cosine", "final_cosine"))
    report["new_weak_turns"] = sum(view["weak_turn"]["newly_failed"]
                                  for name, view in optical["by_view"].items() if name != "front")
    # Keep the original gate visible. This stricter economy check is separate.
    report["quality_preserved"] = (gate["passed"] and not report["identity_declines"]
                                   and not report["new_weak_turns"])
    report["timely_groups"] = all(g["after"] >= 38 for g in summary["complete_under_20s_by_group"])
    report["passed"] = (report["quality_preserved"] and report["timely_groups"]
                        and report["after"]["loaded"]["under_7p"]["mean_including_failures"])
    return report


def _batch(record):
    run = record["result"]
    rows = run["results"]
    key = record["face"], record["pid"], record["dim"]
    if (not all(isinstance(x, str) and x.strip() for x in key[:2]) or type(key[2]) is not bool
            or run["mode"] != "single" or run.get("profile") != "economy"
            or not isinstance(rows, list) or len(rows) != 3):
        raise ValueError
    ids = {row["pid"] for row in rows}
    if len(ids) != 3 or key[1] not in ids or not all(isinstance(x, str) and x.strip() for x in ids):
        raise ValueError
    number = p5_audit._number
    machine = (run["hardware"], number(run["projected_usd_per_hour"], True),
               number(run["inr_per_usd"], True))
    rate = machine[1] * machine[2] / 36
    seconds = number(run["total_seconds"], True)
    cost = number(run["total_paise"], True)
    wall = round(seconds + number(run["queue_seconds"]), 5)
    if (not isinstance(machine[0], str) or not machine[0].strip() or not math.isfinite(rate)
            or abs(cost - seconds * rate) > (1 + rate) * .0000051
            or run["trace"][0]["stage"] != "Input and face checks"):
        raise ValueError
    encoded, stages = set(), {}
    for stage in run["trace"]:
        pid = stage.get("pid")
        if pid is not None:
            if pid not in ids:
                raise ValueError
            stages[pid] = stages.get(pid, 0) + number(stage["seconds"]) * rate
            if stage["stage"] == "Encode three views":
                encoded.add(pid)
    for row in rows:
        if type(row["passed"]) is not bool:
            raise ValueError
        elapsed = number(row["seconds"], True)
        price = number(row["paise"], True)
        # Cumulative row timings include queue time. A product's timed stages
        # must fit inside its allocated price, allowing five-decimal rounding.
        tolerance = .0000051 * (1 + len(run["trace"]) * rate)
        if elapsed > wall + .000011 or stages.get(row["pid"], 0) > price + tolerance:
            raise ValueError
        if row["passed"]:
            release_gate._verify(row)
            if row["pid"] not in encoded or wall >= 20 or price > 20 or elapsed >= 20:
                raise ValueError
            if "single_frame_paise" in row:
                standalone = number(row["single_frame_paise"], True)
                if not price <= standalone <= cost:
                    raise ValueError
    # The request also pays for small amounts of untraced work between frames.
    if sum(row["paise"] for row in rows) > cost + .000021:
        raise ValueError
    return key, machine, cost, wall, rows, stages


def batch_audit(paths):
    seen, machines = set(), set()
    costs, walls, accepted, stages, standalone = [], [], [], [], []
    complete = primaries = hits = 0
    for path in paths:
        with _manifest(path).open(encoding="utf-8") as stream:
            for line, text in enumerate(stream, 1):
                try:
                    key, machine, price, wall, rows, timed = _batch(json.loads(text))
                    if key in seen:
                        raise ValueError
                except (KeyError, IndexError, ValueError, TypeError, AttributeError, OverflowError):
                    raise ValueError(f"Invalid three-frame request on line {line}") from None
                seen.add(key)
                machines.add(machine)
                costs.append(price)
                walls.append(wall)
                complete += all(row["passed"] for row in rows)
                for row in rows:
                    hits += row.get("asset_cached") is True
                    if row["passed"]:
                        primaries += row["pid"] == key[1]
                        accepted.append(row["paise"])
                        stages.append(timed[row["pid"]])
                        if "single_frame_paise" in row:
                            standalone.append(row["single_frame_paise"])
    if len(machines) != 1:
        raise ValueError("Expected nonempty requests with the same machine, rate and FX")
    _, hourly, fx = machines.pop()
    return dict(
        scope=SCOPE + " Three selected frames share one selfie. Accepted prices allocate shared "
        "work across three frames. Frame-only timings sum product-specific stages. Standalone "
        "estimates add all shared work to one frame. Neither is a measured single-frame replay. "
        "Batch verification does not establish paired quality or customer demand.",
        utilization=UTILIZATION, usd_per_hour=hourly, inr_per_usd=fx,
        requests=len(costs), fully_delivered_requests=complete, primary_delivered=primaries,
        requests_under_20s=sum(w < 20 for w in walls),
        attempted_sets=3 * len(costs), delivered_sets=len(accepted), catalogue_hits=hits,
        request_seconds=p5_audit._stats(walls), accepted_frame_only_paise=p5_audit._stats(stages),
        standalone_estimates=len(standalone), estimated_standalone_paise=p5_audit._stats(standalone),
        **_costs(costs, accepted))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pair", nargs=2, action="append", metavar=("BASELINE", "ECONOMY"))
    mode.add_argument("--batch", nargs="+", metavar="RUN")
    args = parser.parse_args(argv)
    try:
        report = audit(args.pair) if args.pair else batch_audit(args.batch)
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(not report["passed"]) if args.pair else 0
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        print(json.dumps(dict(error="Invalid, unmatched or unreadable replay.")))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
