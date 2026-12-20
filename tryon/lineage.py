"""Request-local evidence for the UI. Only the action guard grants access."""
import math
from typing import Literal, NotRequired, TypedDict

from .catalog import SIZE_BANDS
from .face import Reject
from .verify import allow_action

SLOTS = ("front", "right", "left")


class Recovery(TypedDict):
    front_source: Literal["aligned", "generated"]
    routes: list[Literal["isolated_foreground", "frame_recovery", "intermediate_pose"]]
    frame_recovery: NotRequired[dict[str, float]]


class FrameFit(TypedDict, total=False):
    catalogue_width_mm: float
    catalogue_temple_length_mm: float
    catalogue_label: str
    catalogue_band: str
    estimated_width_mm: float
    face_estimate_mm: float
    face_scale: Literal["estimated"]
    temple_appearance: Literal["catalogue photo", "rim colour"]


class Evidence(TypedDict):
    input_photos: int
    turns: NotRequired[Literal["supplied", "synthesized"]]
    verified_yaw_deg: NotRequired[dict[str, float]]
    recovery: NotRequired[Recovery]
    personalization_limits: NotRequired[list[str]]
    requested_pid: str
    fit: NotRequired[FrameFit]
    checked_projections: list[str]
    release: Literal["accepted", "blocked"]
    eligible_actions: list[str]
    cart_review: NotRequired[str]


def _recovery(face: dict) -> Recovery | None:
    """Summarize front preparation without copying images, masks or embeddings."""
    source = face.get("front_source")
    if source not in ("aligned", "generated"):
        return None
    recovery: Recovery = {"front_source": source, "routes": []}
    if face.get("isolated_foreground") is True or any(
            side.get("isolated_foreground") is True for side in face.get("sides",{}).values()):
        recovery["routes"].append("isolated_foreground")
    scores = face.get("frame_recovery")
    if isinstance(scores, dict) and scores:
        recovery["routes"].append("frame_recovery")
        recovery["frame_recovery"] = {
            key: scores[key] for key in ("cosine", "eye_shift_px", "residual")
            if type(scores.get(key)) in (int, float) and math.isfinite(scores[key])
        }
    if face.get("intermediate_pose") is True:
        recovery["routes"].append("intermediate_pose")
    return recovery


def _eligible(pid: str, rows: list[dict]) -> list[str]:
    """Preview against exactly the rows the API will retain for this request."""
    eligible = []
    for action in ("cart", "size", "download", "review"):
        try:
            if allow_action(action, pid, {"results": rows}, consent=action in ("download","review")):
                eligible.append("download_with_consent" if action == "download" else action)
        except Reject:
            continue
    return eligible


def attach_evidence(report: dict, mode: Literal["single", "three"], rows: list[dict]) -> None:
    face = report.get("face", {})
    angles = face.get("angles", [])
    for row in report["results"]:
        evidence: Evidence = {
            "input_photos": 3 if mode == "three" else 1,
            "requested_pid": row["pid"],
            "checked_projections": list(SLOTS[:len(row.get("views", []))]),
            "release": "accepted" if row["passed"] else "blocked",
            "eligible_actions": _eligible(row["pid"], rows),
        }
        review = next((r.get("review") for r in rows if r["pid"]==row["pid"]), None)
        if review:
            evidence["cart_review"] = review
        # Angles are recorded before check_portraits, even on a failed retake.
        if not report.get("retake") and len(angles) == len(SLOTS):
            evidence["turns"] = "supplied" if mode == "three" else "synthesized"
            evidence["verified_yaw_deg"] = dict(zip(SLOTS, angles))
            limits = ["Face scale and hidden ear positions are estimates.",
                      "The preview cannot confirm physical fit."]
            if mode == "single":
                limits.append("Both side views are generated from one photo.")
            recovery = _recovery(face)
            if recovery is not None:
                evidence["recovery"] = recovery
                if recovery["front_source"] == "generated":
                    limits.append("The front view is generated.")
                if "frame_recovery" in recovery:
                    limits.append("Details covered by the original glasses are reconstructed.")
            evidence["personalization_limits"] = limits
        fit = row.get("fit", {})
        if fit.get("width_mm") is not None and fit.get("source") in ("catalog", "assumed"):
            frame: FrameFit = {"face_scale": "estimated"}
            if fit["source"] == "catalog":
                frame["catalogue_width_mm"] = fit["width_mm"]
                if fit.get("band") in SIZE_BANDS:
                    frame["catalogue_band"] = fit["band"]
            else:
                frame["estimated_width_mm"] = fit["width_mm"]
            if fit.get("catalogue_label"):
                frame["catalogue_label"] = fit["catalogue_label"]
            if fit.get("temple_length_mm") is not None:
                frame["catalogue_temple_length_mm"] = fit["temple_length_mm"]
            if fit.get("face_estimate_mm") is not None:
                frame["face_estimate_mm"] = fit["face_estimate_mm"]
            if "temple_texture" in row:
                frame["temple_appearance"] = "catalogue photo" if row["temple_texture"] else "rim colour"
            evidence["fit"] = frame
        row["evidence"] = evidence
