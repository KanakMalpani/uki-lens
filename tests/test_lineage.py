import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from tryon.api import create_app
from tryon.catalog import Frame
from tryon.lineage import attach_evidence


class LineageTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.report = dict(session="private-token",
                           face=dict(angles=[1, -22, 25], similarity=["private-score"]),
                           results=[])
        frames = {"1": Frame("1", Path("one.jpg"), None, 135, "Medium"),
                  "2": Frame("2", Path("two.jpg"), None, None, None)}
        engine = SimpleNamespace(root=Path(root.name), frames=frames,
                                 run=Mock(return_value=self.report))
        self.client = TestClient(create_app(engine), client=("127.0.0.1", 50000))
        self.addCleanup(self.client.close)

    def test_single_selfie_with_two_products(self):
        self.report["face"].update(front_source="aligned", isolated_foreground=False,
                                   intermediate_pose=False)
        views = [dict(yaw=a) for a in self.report["face"]["angles"]]
        self.report["results"] = [
            dict(pid="1", passed=True, views=views, images=["private-photo"]*3,
                 fit=dict(width_mm=135, source="catalog", band="Medium"), temple_texture=True),
            dict(pid="2", passed=True, views=views, images=["private-photo"]*3,
                 fit=dict(width_mm=140, source="assumed", band="M"), temple_texture=False),
        ]
        result = self.client.post("/api/try?ids=1,2", content=b"selfie").json()
        a, b = [row["evidence"] for row in result["results"]]
        self.assertEqual(a["input_photos"], 1)
        self.assertEqual(a["turns"], "synthesized")
        self.assertEqual(a["recovery"], dict(front_source="aligned", routes=[]))
        self.assertEqual(a["recovery"], b["recovery"])
        limits = " ".join(a["personalization_limits"])
        self.assertIn("hidden ear positions are estimates", limits)
        self.assertIn("cannot confirm physical fit", limits)
        self.assertIn("generated from one photo", limits)
        self.assertNotIn("front view is generated", limits)
        self.assertEqual(a["verified_yaw_deg"], dict(front=1, right=-22, left=25))
        self.assertEqual(a["checked_projections"], ["front", "right", "left"])
        self.assertEqual(a["release"], "accepted")
        self.assertEqual([a["requested_pid"], b["requested_pid"]], ["1", "2"])
        self.assertEqual(a["fit"], dict(catalogue_width_mm=135, face_scale="estimated",
                                       catalogue_label="Medium", catalogue_band="Medium",
                                       temple_appearance="catalogue photo"))
        self.assertEqual(b["fit"], dict(estimated_width_mm=140, face_scale="estimated",
                                       temple_appearance="rim colour"))
        self.assertEqual(a["eligible_actions"], ["cart", "size", "download_with_consent"])
        self.assertEqual(b["eligible_actions"], ["cart", "download_with_consent"])
        self.assertNotIn("private", json.dumps([a, b]))
        health = self.client.get("/api/health").json()
        self.assertEqual((health["allowed_actions"], health["denied_actions"]), (0, 0))
        self.assertNotIn("evidence", health["recent"][0])

    def test_intermediate_pose_discloses_generated_front(self):
        self.report["face"].update(front_source="generated", intermediate_pose=True)
        self.report["results"] = [dict(pid="1", passed=True)]
        result = self.client.post("/api/try?ids=1", content=b"selfie").json()
        evidence = result["results"][0]["evidence"]
        self.assertEqual(evidence["recovery"], dict(front_source="generated",
                                                   routes=["intermediate_pose"]))
        self.assertIn("The front view is generated.", evidence["personalization_limits"])

    def test_synthesized_front_needs_confirmation_even_without_intermediate_step(self):
        self.report["face"].update(front_source="generated",intermediate_pose=False)
        self.report["results"] = [dict(pid="1",passed=True)]
        result = self.client.post("/api/try?ids=1",content=b"demo").json()
        evidence = result["results"][0]["evidence"]
        self.assertIn("review",evidence["eligible_actions"])
        self.assertNotIn("cart",evidence["eligible_actions"])
        self.assertIn("reconstructed",evidence["cart_review"])

    def test_recovery_only_exposes_summary_scores_and_does_not_change_session_rows(self):
        self.report["face"].update(
            front_source="aligned", isolated_foreground=True, intermediate_pose=False,
            frame_recovery=dict(cosine=.91, eye_shift_px=1.2, residual=.01,
                                pixels=421, mask="private-mask", image="private-photo"))
        self.report["results"] = [dict(pid="1", passed=True)]
        rows = [dict(pid="1", passed=True, fit=dict(source=None, band=None))]
        before = json.dumps(rows)
        attach_evidence(self.report, "single", rows)
        evidence = self.report["results"][0]["evidence"]
        self.assertEqual(evidence["recovery"], dict(
            front_source="aligned",
            routes=["isolated_foreground", "frame_recovery"],
            frame_recovery=dict(cosine=.91, eye_shift_px=1.2, residual=.01)))
        self.assertNotIn("private", json.dumps(evidence))
        self.assertEqual(json.dumps(rows), before)
        limits = " ".join(evidence["personalization_limits"])
        self.assertIn("original glasses are reconstructed", limits)

    def test_non_numeric_or_nonfinite_recovery_values_are_excluded(self):
        self.report["face"].update(front_source="aligned", frame_recovery=dict(
            cosine="private", eye_shift_px=float("nan"), residual=.012))
        self.report["results"] = [dict(pid="1", passed=False)]
        attach_evidence(self.report, "single", [])
        evidence = self.report["results"][0]["evidence"]
        self.assertEqual(evidence["recovery"]["frame_recovery"], {"residual": .012})
        self.assertEqual(evidence["release"], "blocked")
        self.assertEqual(evidence["eligible_actions"], [])

    def test_real_turns_and_partial_inspection(self):
        self.report["face"].update(front_source="aligned")
        self.report["results"] = [dict(pid="1", passed=False, views=[dict(yaw=1)])]
        files = {slot: ("photo.jpg", slot.encode()) for slot in ("front", "left", "right")}
        result = self.client.post("/api/try?ids=1", files=files).json()
        evidence = result["results"][0]["evidence"]
        self.assertEqual(evidence["input_photos"], 3)
        self.assertEqual(evidence["turns"], "supplied")
        self.assertNotIn("generated", " ".join(evidence["personalization_limits"]))
        self.assertEqual(evidence["checked_projections"], ["front"])
        self.assertEqual(evidence["release"], "blocked")
        self.assertEqual(evidence["eligible_actions"], [])

    def test_retake_does_not_claim_verified_angles_or_fit(self):
        self.report["face"].update(front_source="generated", isolated_foreground=True,
                                   intermediate_pose=True, frame_recovery=dict(cosine=.88))
        self.report["retake"] = dict(code="pose", slot="left")
        self.report["results"] = [dict(pid="1", passed=False, views=[])]
        result = self.client.post("/api/try?ids=1", content=b"selfie").json()
        self.assertEqual(result["results"][0]["evidence"],
                         dict(input_photos=1, requested_pid="1", checked_projections=[],
                              release="blocked", eligible_actions=[]))
