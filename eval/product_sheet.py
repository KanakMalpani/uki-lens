"""Private visual QA for accepted products in one replay, in first-accepted order.

Each numbered PNG stacks the source front, neutral composite and hardware alpha.
No portrait input, rendered people or automatic scoring are involved.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from tryon.catalog import catalog, cutout, product_front


def _sheet(frame):
    product, alpha, lens, _, tinted = cutout(frame)
    h, w = alpha.shape
    front = cv.resize(product_front(frame), (w, h), interpolation=cv.INTER_AREA)
    base = np.full(product.shape, (132, 141, 157), np.float32)
    if tinted:
        base += .78 * lens[:, :, None] * (product - base)
    composite = base + alpha[:, :, None] * (product - base)
    matte = cv.cvtColor(np.uint8(255 * alpha), cv.COLOR_GRAY2BGR)
    return np.vstack((front, composite.astype(np.uint8), matte))


def build(data, pairs, out):
    data = data.resolve(strict=True)
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(data):
        raise ValueError("Choose a new output folder outside the dataset.")
    if pairs.suffix.lower() != ".jsonl" or not pairs.is_file():
        raise ValueError("Supply a replay manifest.")
    root, frames = catalog(data, sizes=[])
    products = root / "PID"
    if products.resolve() != products:
        raise ValueError("Expected a local product directory.")
    accepted = {}
    with pairs.open(encoding="utf-8-sig") as stream:
        for line in stream:
            record = json.loads(line)
            row, = record["result"]["results"]
            if row["pid"] != record["pid"] or type(row["passed"]) is not bool:
                raise ValueError("Invalid replay record.")
            if row["passed"]:
                frame = frames[row["pid"]]
                for photo in (frame.front, *frame.alternatives, frame.temple):
                    if photo is not None and photo.resolve() != photo:
                        raise ValueError("Expected local product photographs.")
                accepted[row["pid"]] = frame
    if not accepted:
        raise ValueError("No accepted products.")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for ordinal, frame in enumerate(accepted.values(), 1):
        ok, encoded = cv.imencode(".png", _sheet(frame))
        if not ok:
            raise ValueError("Image encoding failed.")
        with (out / f"{ordinal:04d}.png").open("xb") as stream:
            stream.write(encoded.tobytes())
    return len(accepted)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Local catalogue root")
    parser.add_argument("--pairs", type=Path, required=True, help="One replay pairs.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="New private folder outside the dataset")
    args = parser.parse_args(argv)
    try:
        count = build(**vars(args))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, cv.error):
        print("Cannot create sheets. Check the replay, catalogue and fresh output folder.", file=sys.stderr)
        return 1
    print(f"Wrote {count} private product sheet{'s' if count != 1 else ''} in first-accepted order.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
