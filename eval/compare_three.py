"""Replay one fixed group as real three-product requests on the economy engine.

python eval/compare_three.py --faces DIR --replay BASE/pairs.jsonl --out NEW_DIR

Every case keeps its primary frame and lighting. Add two unused catalogue
products in sorted PID order per request, excluding all primary products.
Keep the output directory private. Only the aggregate summary goes to stdout.
"""
import argparse
import json
from pathlib import Path
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.economy_audit import batch_audit
from tryon.evaluation import IMAGE_SUFFIXES


def _cases(faces, replay):
    root = faces.resolve()
    cases, seen, primaries = [], set(), set()
    with replay.open(encoding="utf-8") as stream:
        for line, text in enumerate(stream, 1):
            try:
                case = json.loads(text)
                relative, pid, dim = Path(case["face"]), case["pid"], case["dim"]
                photo = (root / relative).resolve()
                if (relative.is_absolute() or not photo.is_relative_to(root)
                        or photo.suffix.lower() not in IMAGE_SUFFIXES or not photo.is_file()
                        or photo in seen or type(dim) is not bool
                        or not isinstance(pid, str) or not pid.strip() or pid in primaries):
                    raise ValueError
            except (OSError, KeyError, TypeError, ValueError):
                raise ValueError(f"Invalid or duplicate replay input on line {line}") from None
            seen.add(photo)
            primaries.add(pid)
            cases.append((photo, pid, dim))
    if not cases:
        raise ValueError("Empty replay")
    return cases


def run(faces, replay, out, data, sizes):
    cases = _cases(faces, replay)
    if not sizes.is_file():
        raise ValueError("Missing size CSV")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use an empty output directory for a fresh product history")

    start = time.perf_counter()
    from tryon.engine import Engine
    engine = Engine(data, [sizes], economy=True, product_memory_path=out / "product-memory.sqlite3")
    primaries = {pid for _, pid, _ in cases}
    available = set(engine.frames)
    extras = sorted(available - primaries)
    if not primaries <= available or len(extras) < 2 * len(cases):
        raise ValueError("Catalogue must include each primary and two unused products per input")
    engine.warmup()
    startup = round(time.perf_counter() - start, 3)

    records = []
    for i, (photo, pid, dim) in enumerate(cases):
        ids = [pid, extras[2*i], extras[2*i + 1]]
        result = engine.run(photo.read_bytes(), ids, dim=dim, images=False)
        if [row["pid"] for row in result["results"]] != ids:
            raise ValueError(f"Missing or unexpected result on line {i+1}")
        for row in result["results"]:
            row.pop("images", None)
        record = dict(face=photo.relative_to(faces.resolve()).as_posix(), pid=pid, dim=dim, result=result)
        records.append(json.dumps(record, allow_nan=False, ensure_ascii=False))

    # Publish a manifest only after every input has a response, including retakes.
    with (out / "pairs.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(records) + "\n")
    summary = batch_audit([out])
    summary.update(startup_seconds=startup, unique_products=len(cases) * 3)
    with (out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("../datasets/tryon"))
    parser.add_argument("--sizes", type=Path, default=Path("../datasets/frame_sizes.csv"))
    args = parser.parse_args(argv)
    try:
        summary = run(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    except OSError:
        parser.error("Cannot read replay inputs or write output")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
