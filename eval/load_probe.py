"""Fixed-rate loopback probe. Rotate samples and products independently in input order."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.client import HTTPException
import json
from time import monotonic, sleep
from urllib.parse import urlencode

from .monitor import _pictures, _post
from .release_gate import _number, _verify
from .p5_audit import _stats


def attempt(port, sample, pid, scheduled, *, record_cost=None):
    try:
        status, response = _post(port, "/api/try?" + urlencode(dict(ids=pid, sample=sample)))
        elapsed = monotonic() - scheduled
        if status != 200:
            # This demo returns 503 only before entering the inference worker.
            if status == 503 and record_cost is not None:
                record_cost(0.)
            return ("busy" if status == 503 else "http_error"), elapsed
        # Account for inference even on retakes and failed verification.
        cost = None
        if isinstance(response, dict) and "total_paise" in response:
            cost = _number(response, "total_paise", positive=True)
            if record_cost is not None:
                record_cost(cost)
        row, = response["results"]
        if not isinstance(row, dict) or row["pid"] != pid or row["passed"] is not True:
            return "rejected", elapsed
        _verify(row)
        if _pictures(row["images"]) is None:
            return "invalid_image", elapsed
        if cost is None:
            return "failed", elapsed
        if elapsed >= 20 or cost > 20:
            return "budget", elapsed
        return "completed", elapsed
    except (HTTPException, OSError, KeyError, TypeError, ValueError, OverflowError):
        return "failed", monotonic()-scheduled


def measure(port, sample, pid, count, rate):
    if not 1 <= count <= 40 or not .25 <= rate <= 4 or not 1 <= port <= 65535:
        raise ValueError("Use 1–40 requests, 0.25–4 requests/s and a valid loopback port.")
    samples, pids = sample.split(","), pid.split(",")
    if not all(s.isascii() and s.isdigit() for s in samples + pids):
        raise ValueError("Use comma-separated numeric sample numbers and product IDs.")
    costs = [None] * count
    with ThreadPoolExecutor(max_workers=8) as workers:
        start = monotonic()
        futures = []
        for i in range(count):
            scheduled = start + i/rate
            sleep(max(0., scheduled-monotonic()))
            futures.append(workers.submit(attempt, port, samples[i % len(samples)], pids[i % len(pids)],
                                          scheduled, record_cost=partial(costs.__setitem__, i)))
        rows = [f.result() for f in futures]
    elapsed = monotonic()-start
    counts = Counter(s for s, _ in rows)
    # A transport failure may have incurred work. A missing price is unknown.
    total = round(sum(costs), 5) if None not in costs else None
    delivered = counts["completed"]
    return dict(requests=count, offered_per_second=rate, outcomes=dict(counts),
                rows=[dict(schedule_index=i, status=s, latency_seconds=round(t, 5))
                      for i, (s, t) in enumerate(rows)],
                unpriced_requests=costs.count(None), compute_paise=total,
                compute_paise_per_delivered_set=round(total/delivered, 5) if delivered and total is not None else None,
                fraction_delivered=counts["completed"]/count,
                delivered_per_second=round(counts["completed"]/max(elapsed,1e-6),3),
                scheduled_to_response_seconds=_stats([t for _,t in rows]),
                completed_seconds=_stats([t for s,t in rows if s=="completed"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--sample", default="0", help="One or more comma-separated local practice sample numbers")
    parser.add_argument("--pid", required=True, help="One or more comma-separated local catalogue product IDs")
    parser.add_argument("--count",type=int,default=8)
    parser.add_argument("--rate",type=float,default=1.)
    report = measure(**vars(parser.parse_args()))
    print(json.dumps(report,indent=2,allow_nan=False))
    raise SystemExit(int(report["fraction_delivered"] < .95))
