"""Exercise isolated catalogue repair, persistent recheck and guarded demo cart in process."""
import argparse
import base64
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from PIL import Image

from tryon.api import MAX_BYTES, create_app
from tryon.catalog import catalog
from tryon.engine import Engine
from tryon.product_memory import ProductMemory
from .monitor import _pictures
from .release_gate import _verify


class DrillFailure(Exception):
    """Only static step names are safe to print."""


def _check(ok, stage):
    if not ok:
        raise DrillFailure(stage)


def _attempt(client, photo, key, output):
    response = client.post("/api/try?ids=1", content=photo)
    _check(response.status_code == 200, key + "_request")
    report = response.json()
    row, = report["results"]
    _check(row["pid"] == "1" and report["mode"] == "single", key + "_selection")
    _check("retake" not in report, "practice_face_rejected")
    output[key] = dict(passed=row["passed"], projected_paise=report["total_paise"],
                       engine_seconds=report["total_seconds"],
                       trace=[{k: step[k] for k in ("stage", "seconds", "paise")}
                              for step in report["trace"]])
    return report["session"], row, report.get("temples", {})


def _check_details(frame, temples):
    from tryon.temple import panel_for

    _check(set(temples) == {"1"}, "temple_selection")
    item = temples["1"]
    _check(item.get("photo") is (frame.temple is not None), "temple_source")
    _check(item.get("panel") is (panel_for(frame) is not None), "temple_panel")
    details = item.get("details")
    _check(isinstance(details, list) and len(details) == 2 and all(details)
           and details[0] != details[1], "distinct_temple_details")
    for encoded in details:
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)), formats=["JPEG"]) as image:
            _check(image.mode == "RGB" and image.width >= 760 and image.height >= 592
                   and any(high-low > 10 for low, high in image.getextrema()), "temple_jpeg")
    return dict(decoded_details=2, side_photo=item["photo"], panel_visible=item["panel"])


def _action(client, session, name, expected, actions, label):
    response = client.post("/api/action", json=dict(session=session, pid="1", action=name,
                                                   consent=name=="review"))
    actions[label] = response.status_code
    _check(response.status_code == expected, label)
    if expected == 200:
        _check(response.json()["cart"] == (["1"] if name == "cart" else []), label + "_state")
    else:
        reason = {"cart_failed": "This frame has no accepted result",
                  "unknown_action": "Action unavailable.",
                  "before_review": "Review all three portraits"}[label]
        _check(response.json()["detail"].startswith(reason), label + "_policy")


def run(front, face, *, require_review=False, temple_preview=False):
    output = dict(passed=False, actions={})
    try:
        _check(all(p.is_file() and 0 < p.stat().st_size <= MAX_BYTES for p in (front, face)),
               "input_files")
        original, photo = front.read_bytes(), face.read_bytes()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            copy = root / "PID" / "1" / "front.jpg"
            copy.parent.mkdir(parents=True)
            copy.write_bytes(b"deliberately corrupt product")
            if temple_preview and front.parent.parent.name == "PID":
                # Only the side associated with this catalogue front can enter
                # the isolated fixture. Never pick a nearby file by similarity.
                _, frames = catalog(front.parent.parent.parent)
                source = frames.get(front.parent.name)
                _check(source is not None and front.resolve() == source.front, "temple_catalogue_front")
                if source.temple:
                    _check(0 < source.temple.stat().st_size <= MAX_BYTES, "temple_input")
                    copy.with_name("temple.png").write_bytes(source.temple.read_bytes())
            db = root / "memory.sqlite3"
            engine = Engine(root, product_memory_path=db)
            engine.temple_preview = temple_preview
            engine.warmup()
            with TestClient(create_app(engine)) as client:
                actions = output["actions"]
                failed_session, failed, blocked = _attempt(client, photo, "broken", output)
                _check(not blocked, "blocked_temple_details")
                fault = failed.get("product_memory", {})
                _check(failed["passed"] is False and not failed.get("images")
                       and fault.get("status") == "flagged" and fault.get("check") == "extraction",
                       "extraction_not_flagged")
                _action(client, failed_session, "cart", 403, actions, "cart_failed")

                copy.write_bytes(original)
                # Reopen the store without loading the models twice.
                engine.product_memory = ProductMemory(db)
                pending = engine.product_memory.route("1")
                _check(pending["status"] == "pending" and pending["previous_check"] == "extraction",
                       "pending_after_reopen")
                output["pending_after_reopen"] = "extraction"
                session, row, temples = _attempt(client, photo, "restored", output)
                _check(session != failed_session and row["passed"] is True, "restored_rejected")
                event = row["product_memory"]
                counts = engine.product_memory.summary()
                _check(event["status"] == "recovered" and event["route"] == "fresh"
                       and event["catalogue_photos"] == "changed" and row["asset_cached"] is False
                       and not counts["pending_pids"]
                       and counts["failures"] == counts["rechecks"] == counts["recovered"] == 1,
                       "fresh_recovery")
                _verify(row)
                _check(_pictures(row["images"]) is not None, "three_distinct_jpegs")
                if temple_preview:
                    output["temple_preview"] = _check_details(engine.frames["1"], temples)
                output["recheck"] = dict(route=event["route"], status=event["status"],
                                         catalogue_photos=event["catalogue_photos"], decoded_views=3)
                _action(client, session, "unknown", 403, actions, "unknown_action")
                review = bool(row["evidence"].get("cart_review"))
                output["review_required"] = review
                _check(review or not require_review, "choose_a_review_case")
                if review:
                    _action(client, session, "cart", 403, actions, "before_review")
                    _action(client, session, "review", 200, actions, "simulated_confirmation")
                _action(client, session, "cart", 200, actions, "cart_accepted")
        output["passed"] = True
    except DrillFailure as error:
        output["failed_check"] = str(error)
    except Exception as error:
        # A model or I/O exception may contain a path or raw input details.
        output["failed_check"] = type(error).__name__
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", required=True, type=Path, help="Local catalogue front photograph")
    parser.add_argument("--face", required=True, type=Path, help="Authorised synthetic practice selfie")
    parser.add_argument("--temple-preview", action="store_true",
                        help="Check both detail JPEGs. Use a PID directory front for the matching side photo.")
    parser.add_argument("--require-review", action="store_true",
                        help="Fail unless the selfie triggers the simulated confirmation path")
    report = run(**vars(parser.parse_args(argv)))
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
