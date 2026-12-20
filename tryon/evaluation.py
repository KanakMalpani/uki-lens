"""Deterministic, privacy-preserving evaluation harness for try-on engines."""

from __future__ import annotations

import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * percentile
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return round(values[lo] + (values[hi] - values[lo]) * (pos - lo), 4)


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _drift(views: list[dict]) -> float | None:
    # Width is already corrected for yaw by the verifier. The span across
    # all three views is expressed as a percentage of the frontal width.
    widths = [v.get("normalized_width_px") for v in views]
    if all(_finite(w) and w > 0 for w in widths):
        return 100 * (max(widths) - min(widths)) / widths[0]
    return None


def quality_summary(rows: list[dict], reference: list[dict] | None = None) -> dict:
    """Summarize accepted triples, matching optional evidence by case and view.

    For replay, supply reference rows in the same case order. A missing metric
    in either run excludes just that observation from both paired summaries.
    """
    triples = []
    for row, other in zip(rows, reference if reference is not None else rows, strict=True):
        if (row.get("passed") and other.get("passed")
                and len(row.get("views", [])) == len(other.get("views", [])) == 3):
            triples.append((row["views"], other["views"]))

    drifts = [d for views, paired in triples
              if (d := _drift(views)) is not None and _drift(paired) is not None]
    by_view, all_offsets, all_errors = {}, [], []
    weak_turns = 0
    for index, (name, target) in enumerate((("front", 0), ("right", -24), ("left", 24))):
        contacts = Counter()
        offsets, gaps, errors = [], [], []
        weak = 0
        for views, paired in triples:
            view, match = views[index], paired[index]
            if _finite(view.get("bridge_offset_px")) and _finite(match.get("bridge_offset_px")):
                offsets.append(abs(view["bridge_offset_px"]))
            if not target:
                continue
            if _finite(view.get("yaw")) and _finite(match.get("yaw")):
                errors.append(abs(view["yaw"] - target))
                weak += abs(view["yaw"]) < 17
            modes = ("ear", "hair", "estimated", "none")
            if view.get("ear_contact") in modes and match.get("ear_contact") in modes:
                contacts[view["ear_contact"]] += 1
                if (view["ear_contact"] == match["ear_contact"] == "ear"
                        and _finite(view.get("ear_gap_px")) and _finite(match.get("ear_gap_px"))):
                    gaps.append(view["ear_gap_px"])

        all_offsets.extend(offsets)
        all_errors.extend(errors)
        weak_turns += weak
        by_view[name] = dict(bridge_views=len(offsets), median_abs_bridge_offset_px=_percentile(offsets, .5))
        if target:
            by_view[name].update(
                turns=len(errors), weak_turns=weak,
                mean_abs_turn_error_deg=round(statistics.mean(errors), 4) if errors else None,
                ear_contact=dict(contacts), measured_gaps=len(gaps),
                median_ear_gap_px=_percentile(gaps, .5), max_ear_gap_px=max(gaps, default=None),
            )
    return dict(accepted_triples=len(triples), scale_sets=len(drifts),
                median_scale_drift_pct=_percentile(drifts, .5),
                bridge_views=len(all_offsets), median_abs_bridge_offset_px=_percentile(all_offsets, .5),
                turns=len(all_errors), weak_turns=weak_turns,
                mean_abs_turn_error_deg=round(statistics.mean(all_errors), 4) if all_errors else None,
                by_view=by_view)


def _prior_failed(row: dict, line_no: int) -> bool:
    """A missing result counted as incomplete in the original evaluation."""
    result = row.get("result")
    rows = result.get("results", []) if isinstance(result, dict) else None
    if not isinstance(rows, list) or len(rows) > 1:
        raise ValueError(f"invalid prior evaluation result at line {line_no}")
    if rows:
        prior = rows[0]
        if (not isinstance(prior, dict) or not isinstance(prior.get("passed"), bool)
                or str(prior.get("pid", row["pid"])) != str(row["pid"])):
            raise ValueError(f"invalid prior evaluation result at line {line_no}")
        if prior["passed"]:
            return False
    if not isinstance(row.get("dim"), bool):
        raise ValueError(f"missing or invalid prior dim flag at line {line_no}")
    return True


def evaluate(
    engine: Any,
    faces: Path,
    output: Path,
    count: int = 40,
    seed: int = 73,
    replay: Path | None = None,
    *,
    replay_failures: Path | None = None,
) -> dict:
    """Run a deterministic sample or replay manifest and write JSONL reports.

    Replay manifest rows must contain ``face`` and ``pid``; ``dim`` is retained
    when present. Face paths may be relative to the manifest or to ``faces``.
    Failure replay selects rejected pairs from a previous evaluation directory.
    """
    faces, output = Path(faces).resolve(), Path(output)
    if replay_failures is not None:
        if replay is not None:
            raise ValueError("choose either replay or replay_failures")
        if Path(replay_failures).resolve() == output.resolve():
            raise ValueError("use a different output directory to preserve the prior evaluation")
        replay = Path(replay_failures) / "pairs.jsonl"
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    frames = sorted(str(pid) for pid in engine.frames)
    search_roots = [faces / gender for gender in ("Female", "Male")]
    if not any(root.is_dir() for root in search_roots):
        search_roots = [faces]
    images = sorted(
        p for root in search_roots for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and _inside(p,faces)
    )
    limit = min(len(images), len(frames))
    if replay is None and count > limit:
        raise ValueError(f"count {count} exceeds available unique pairs ({limit})")
    if not frames:
        raise ValueError("engine has no frames")

    pairs: list[tuple[Path, str, bool | None]] = []
    if replay is not None:
        manifest = Path(replay)
        if manifest.resolve() in {(output / name).resolve() for name in
                                  ("pairs.jsonl", "failures.jsonl", "summary.json")}:
            raise ValueError("use a different output directory to preserve the replay manifest")
        with manifest.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if replay_failures is not None and not _prior_failed(row, line_no):
                    continue
                rel = Path(row["face"])
                # Generated pairs are always relative to the faces directory.
                candidates = [faces / rel]
                if replay_failures is None:
                    candidates.insert(0, manifest.parent / rel)
                face = next((candidate.resolve() for candidate in candidates
                             if candidate.exists() and _inside(candidate, faces)), None)
                if face is None:
                    raise ValueError(f"replay face is outside faces or missing at line {line_no}")
                if not _inside(face, faces) or not face.is_file():
                    raise ValueError(f"replay face is outside faces or missing at line {line_no}")
                pid = str(row["pid"])
                if pid not in frames:
                    raise ValueError(f"unknown frame id in replay at line {line_no}: {pid}")
                pairs.append((face, pid, bool(row["dim"]) if "dim" in row else None))
        if len(pairs) > limit:
            raise ValueError("replay exceeds available unique pairs")
        if len({p for p, _, _ in pairs}) != len(pairs) or len({pid for _, pid, _ in pairs}) != len(pairs):
            raise ValueError("replay must use unique photos and frame ids")
    else:
        rng = random.Random(seed)
        chosen_images = rng.sample(images, count)
        chosen_frames = rng.sample(frames, count)
        pairs = [(face, pid, None) for face, pid in zip(chosen_images, chosen_frames)]

    output.mkdir(parents=True, exist_ok=True)
    records, failures = [], []
    for index, (face, pid, replay_dim) in enumerate(pairs):
        dim = replay_dim if replay_dim is not None else index % 2 == 1
        result = engine.run(face.read_bytes(), [pid], dim=dim)
        record = {"face": face.relative_to(faces).as_posix(), "pid": pid, "dim": dim, "result": result}
        records.append(record)
        rows = result.get("results", [])
        if not rows or not rows[0].get("passed", False):
            failures.append(record)

    def write_jsonl(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    write_jsonl(output / "pairs.jsonl", records)
    write_jsonl(output / "failures.jsonl", failures)
    passed = [r["result"]["results"][0] for r in records if r["result"].get("results") and r["result"]["results"][0].get("passed")]
    all_rows = [record["result"]["results"][0] for record in records if record["result"].get("results")]
    latencies = [float(r.get("seconds", 0)) for r in all_rows]
    costs = [float(r.get("paise", 0)) for r in all_rows]
    reasons: dict[str, int] = {}
    for record in failures:
        rows = record["result"].get("results", [])
        reason = str(rows[0].get("reason", "unknown")) if rows else "missing_result"
        reasons[reason] = reasons.get(reason, 0) + 1
    n, ok = len(records), len(passed)
    required = 38 if n == 40 else (int(n * 0.95 + 0.999999) if n else 0)
    under_20 = sum(t <= 20 for t in latencies)
    timely = sum(row["seconds"] <= 20 for row in passed)
    summary = {
        "requested": n if replay else count, "evaluated": n, "passed": ok, "failed": n - ok,
        "by_input": {name:dict(evaluated=sum(r["dim"]==flag for r in records),
                            passed=sum(r["dim"]==flag for r in records)-sum(r["dim"]==flag for r in failures))
                     for name,flag in (("original",False),("simulated_dim",True))},
        "quality_gate": {"required_passes": required, "met": n > 0 and ok >= required},
        "quality": quality_summary(passed),
        "latency_seconds": {"raw_values": latencies, "p50": _percentile(latencies, .50), "p95": _percentile(latencies, .95),
                            "within_20_seconds": under_20, "complete_within_20":timely, "time_gate": bool(n) and timely >= required},
        "cost_paise": {"raw_values": costs, "mean": round(statistics.mean(costs), 4) if costs else None,
                       "max": max(costs) if costs else None,
                       "all_at_or_below_20": len(costs)==n and bool(costs) and all(c <= 20 for c in costs)},
        "rejection_reasons": reasons,
        "privacy": "No face images are written to the evaluation output.",
        "interpretation": "Latency and quality gates are reported separately; this harness does not claim performance beyond this sample.",
    }
    if replay_failures is not None:
        # Even 40 selected failures are a biased subset, not a fresh gate run.
        summary["quality_gate"] = {"required_passes": None, "met": None}
        summary["latency_seconds"]["time_gate"] = None
        summary["recovery"] = dict(previously_failed=n, recovered=ok, still_failed=n - ok)
        summary["status"] = "no_failures" if not n else (
            "passed" if timely == n and summary["cost_paise"]["all_at_or_below_20"] else "failed"
        )
        summary["interpretation"] = (
            "Failure replay only. This subset cannot measure the 40-case gate or regressions on prior passes."
        )
    with (output / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return summary
