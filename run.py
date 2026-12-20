"""Run one request, the local demonstration, or a deterministic evaluation."""
import argparse
import base64
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=os.getenv("DATA_DIR","../datasets/tryon"))
    parser.add_argument("--sizes", type=Path, help="Optional PID dimensions CSV")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--hourly-usd", type=float, default=1.861)
    parser.add_argument("--economy", action="store_true", help="Use parallel verification and reuse matching masks by default")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--photo", type=Path, help="Save one approved three-view set per PID")
    mode.add_argument("--eval", action="store_true", help="Run the evaluation")
    parser.add_argument("--ids", help="Comma-separated catalogue IDs for --photo")
    parser.add_argument("--left", type=Path, help="Photo with the wearer turned to their left")
    parser.add_argument("--right", type=Path, help="Photo with the wearer turned to their right")
    parser.add_argument("--faces", type=Path, help="Override AI Characters for --eval")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=73)
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--replay", type=Path, help="Replay an evaluation JSONL file")
    replay.add_argument("--replay-failures", type=Path,
                        help="Retry only failures in a prior evaluation directory's pairs.jsonl")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--temple-preview", action="store_true", help="Enable local side hardware inspection")
    parser.add_argument("--deep-turns", action="store_true", help="Enable 60/65 degree profile inspection with three photos")
    args = parser.parse_args()
    if bool(args.photo) != bool(args.ids):
        parser.error("--photo and --ids are used together")
    if bool(args.left) != bool(args.right) or (args.left and not args.photo):
        parser.error("Supply --photo alone or --photo with both --left and --right")
    if args.replay and not args.eval:
        parser.error("--replay requires --eval")
    if args.replay_failures and not args.eval:
        parser.error("--replay-failures requires --eval")

    start = time.perf_counter()
    from tryon.engine import Engine
    from tryon.face import Reject

    default_root = Path("../datasets/tryon").resolve()
    sizes = [args.sizes] if args.sizes else None
    if args.sizes and not args.sizes.is_file():
        parser.error("Size file not found")
    if sizes is None and args.data.resolve() in (default_root,default_root/"AI_Tryon_Synthetic_Data"):
        sizes = [Path("catalog/frame_sizes.csv"), default_root.parent/"frame_sizes.csv",
                 default_root/"AI_Tryon_Synthetic_Data/frame_sizes.csv"]
    memory = None if args.eval or args.photo else Path("data/product-memory.sqlite3")
    if args.deep_turns:
        args.temple_preview = True
    if args.temple_preview and memory:
        memory = Path("data/temple-preview.sqlite3")
    engine = Engine(args.data, sizes, args.hourly_usd, product_memory_path=memory, economy=args.economy)
    engine.temple_preview = args.temple_preview
    engine.deep_preview = args.deep_turns
    engine.warmup()
    startup = round(time.perf_counter()-start,3)
    print(f"{engine.vision.studio.hardware} | {len(engine.frames)} frames | startup {startup}s",flush=True)

    if args.eval:
        from tryon.evaluation import evaluate
        faces = args.faces or engine.root/"AI Characters"
        result = evaluate(engine, faces.resolve(), args.out, args.count, args.seed,
                          args.replay, replay_failures=args.replay_failures)
        print(json.dumps(result,indent=2))
        if args.replay_failures:
            return int(result["status"] == "failed")
        return 0 if result["latency_seconds"]["time_gate"] and result["cost_paise"]["all_at_or_below_20"] else 1

    if args.photo:
        try:
            sides = {"left":args.left.read_bytes(),"right":args.right.read_bytes()} if args.left else None
            report = engine.run(args.photo.read_bytes(), args.ids.split(","), images=True, sides=sides)
        except Reject as exc:
            parser.error(str(exc))
        folder = args.out / report["session"]
        folder.mkdir(parents=True)
        for row in report["results"]:
            for angle, im in zip(("front","right","left"),row.pop("images",[])):
                (folder/f"{row['pid']}-{angle}.jpg").write_bytes(base64.b64decode(im))
            print(row["pid"], row["reason"] or "OK", row["seconds"],"seconds",row["paise"],"projected paise")
        report["startup_seconds"] = startup
        (folder/"trace.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(folder.resolve())
        return int(any(not r["passed"] for r in report["results"]))

    import uvicorn
    from tryon.api import create_app
    uvicorn.run(create_app(engine, settings=Path("data/demo-picks.json")),
                host="127.0.0.1",port=args.port,access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
