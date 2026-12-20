"""Replay consented captures against a warm local server. Emit only JSON diagnostics."""
import argparse
import io
import json
import math
from pathlib import Path
from time import perf_counter

import cv2 as cv
import httpx
import numpy as np
from PIL import Image, ImageOps


def load_photo(path):
    # Match read_photo's bounds, orientation and thumbnail. Drop metadata.
    if path.stat().st_size > 15_000_000:
        raise ValueError
    with Image.open(path, formats=["PNG", "JPEG", "WEBP"]) as image:
        if image.width * image.height > 24_000_000 or min(image.size) < 128:
            raise ValueError
        image.thumbnail((2048, 2048))
        return ImageOps.exif_transpose(image).convert("RGB")


def png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG", exif=b"", icc_profile=None)
    return stream.getvalue()


def cases(photos):
    normal = {slot: png(image) for slot, image in photos.items()}
    for name, gain in (("normal", 1), ("dim", .38), ("bright", 1.35)):
        views = normal if gain == 1 else {
            slot: png(Image.fromarray(cv.convertScaleAbs(np.asarray(image), alpha=gain)))
            for slot, image in photos.items()
        }
        yield name, {"front": views["front"]}, ()
        yield name, views, ()

    # The engine validates the wearer's right side first.
    yield "duplicate", dict(normal, right=normal["front"]), ("duplicate",)
    yield "swapped", dict(normal, right=normal["left"], left=normal["right"]), ("wrong_side",)
    front = photos["front"]
    far = Image.new("RGB", (1024, 1024), "gray")
    small = front.copy()
    small.thumbnail((132, 132))
    far.paste(small, ((1024-small.width)//2, (1024-small.height)//2))
    yield "far", {"front": png(far)}, ("too_far", "no_face")
    yield "blank", {"front": png(Image.new("RGB", (512, 512), "gray"))}, ("no_face",)
    blur = cv.GaussianBlur(np.asarray(front), (0, 0), min(front.size) / 45)
    yield "blur", {"front": png(Image.fromarray(blur))}, ("blur", "no_face", "low_contrast")
    yield "invalid", {"front": b"not an image"}, ("invalid_photo",)


def amount(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError
    return value


def check(result, report, ids, expected):
    rows = report["results"]
    if report["mode"] != result["mode"] or [row["pid"] for row in rows] != ids:
        raise ValueError
    passed = sum(row["passed"] is True for row in rows)
    peak = max(amount(row["paise"]) for row in rows)
    result.update(passed=passed, seconds=amount(report["total_seconds"]),
                  paise=amount(report["total_paise"]), max_set_paise=peak)
    retake = report.get("retake")
    if retake:
        code, slot = retake["code"], retake["slot"]
        known = {"invalid_photo", "no_face", "too_far", "glare", "too_dark", "low_contrast",
                 "blur", "multiple_faces", "pose", "clipped", "obstruction", "front_pose",
                 "wrong_side", "duplicate", "identity", "missing_view"}
        result.update(code=code if code in known else "unknown",
                      slot=slot if slot in ("front", "left", "right") else "unknown")
        return (code in expected and slot == ("right" if result["mode"] == "three" else "front")
                and all(row["passed"] is False and not row.get("images") for row in rows))
    return (not expected and passed == len(ids) and peak <= 20 and result["seconds"] <= 20
            and all(isinstance(row["images"], list) and len(row["images"]) == 3
                    and all(isinstance(im, str) and im for im in row["images"]) for row in rows))


def run_case(client, ids, name, views, expected, *, profile=None):
    mode = "single" if len(views) == 1 else "three"
    payload = (dict(content=views["front"]) if mode == "single" else
               dict(files={slot: (slot+".png", blob, "image/png") for slot, blob in views.items()}))
    result = dict(case=name, mode=mode, requested=len(ids), ok=False)
    start = perf_counter()
    try:
        params = {"ids": ",".join(ids)}
        if profile:
            params["profile"] = profile
        response = client.post("/api/try", params=params, **payload)
        result["http"] = response.status_code
        if response.status_code == 200:
            data = response.json()
            if profile and data.get("profile") != profile:
                raise ValueError
            result["ok"] = check(result, data, ids, expected)
    except httpx.HTTPError:
        result["error"] = "transport"
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        result["error"] = "invalid_report"
    result["wall_seconds"] = round(perf_counter() - start, 5)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    slots = ("front", "left", "right")
    for slot in slots:
        parser.add_argument("--"+slot, type=Path, required=True, help="Wearer's "+slot+" photo")
    parser.add_argument("--ids", required=True, help="Comma-separated catalogue IDs")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--profile", choices=("standard","economy"))
    args = parser.parse_args(argv)
    ids = args.ids.split(",")
    if not (1 <= len(ids) <= 10 and len(ids) == len(set(ids)) and
            all(pid.isascii() and pid.isdigit() for pid in ids)):
        parser.error("Provide one to ten distinct numeric product IDs.")
    if not 1 <= args.port <= 65535:
        parser.error("Invalid local port.")
    try:
        photos = {slot: load_photo(getattr(args, slot)) for slot in slots}
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
        parser.error("Provide three readable JPEG, PNG or WebP photos within upload limits.")
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", trust_env=False,
                      follow_redirects=False, timeout=30) as client:
        results = [run_case(client, ids, *case, profile=args.profile) for case in cases(photos)]
    failures = sum(not row["ok"] for row in results)
    print(json.dumps(dict(cases=results, failures=failures), indent=2))
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
