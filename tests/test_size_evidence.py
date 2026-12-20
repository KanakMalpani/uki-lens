"""Catalogue measurements are independent of any estimate of wearer fit."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from fastapi.testclient import TestClient

from tryon.api import create_app
from tryon.catalog import Frame, catalog
from tryon.face import Reject
from tryon.render import fit as project_fit
from tryon.verify import allow_action


class SizeEvidenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_independent_optional_dimensions_and_invalid_rows(self):
        for pid in "1234567":
            folder = self.root/"PID"/pid
            folder.mkdir(parents=True)
            (folder/"front.jpg").touch()
        sizes = self.root/"frame_sizes.csv"
        sizes.write_text("pid,frame_width_mm,temple_length_mm,frame_size_label,status\n"
                         "1,132,145.5,Narrow,ok\n"
                         "2,139,,Wide,ok\n"
                         "3,135,inf,Medium,ok\n"
                         "4,135,-1,Medium,ok\n"
                         "5,135,bad,Medium,ok\n"
                         "6,135,145,Medium,not_found\n"
                         "7,,145,Wide,ok\n")
        _, frames = catalog(self.root)
        self.assertEqual(frames["1"].temple_length_mm, 145.5)
        for pid in "2345":
            self.assertIsNone(frames[pid].temple_length_mm)
            self.assertIsNotNone(frames[pid].width)
        self.assertIsNone(frames["6"].width)
        self.assertIsNone(frames["6"].label)
        self.assertIsNone(frames["6"].temple_length_mm)
        self.assertIsNone(frames["7"].width)
        self.assertEqual(frames["7"].temple_length_mm, 145)
        sizes.write_text("pid,frame_width_mm,frame_size_label\n1,130,Narrow\n")
        _, frames = catalog(self.root)
        self.assertEqual(frames["1"].band, "Narrow")
        self.assertIsNone(frames["1"].temple_length_mm)

    def test_offline_projection_also_distinguishes_labels_from_bands(self):
        points = np.zeros((478,3))
        points[454,0],points[473,0] = 260,115
        view = SimpleNamespace(points=points)
        frame = Frame("1",None,None,135,"8-12 yrs",temple_length_mm=134)
        estimate = project_fit(view,frame)
        self.assertIsNone(estimate["band"])
        self.assertEqual(estimate["label_kind"],"age")
        self.assertEqual(estimate["temple_length_mm"],134)
        frame.label = "Medium"
        self.assertEqual(project_fit(view,frame)["band"],"Medium")
        self.assertEqual(project_fit(view,frame)["scale"],estimate["scale"])

    def test_ambiguous_age_and_unknown_labels_never_authorize_size(self):
        for label in ("Medium/Wide", "Teens", "8-12 yrs", "S", "M", "L", "wide", None):
            with self.subTest(label=label):
                session = dict(results=[dict(pid="1", passed=True, fit=dict(source="catalog", band=label))])
                with self.assertRaises(Reject):
                    allow_action("size", "1", session)
                self.assertTrue(allow_action("cart", "1", session))

    def test_catalogue_and_session_agree_without_guessing_a_wearer_band(self):
        cases = {"Extra Narrow": "band", "Narrow": "band", "Medium": "band", "Wide": "band",
                 "Extra Wide": "band", "Medium/Wide": "ambiguous", "5-8 yrs": "age", "Teens": "age",
                 "S": "unknown", "L": "unknown", None: "unknown"}
        frames = {str(i): Frame(str(i), self.root/"front.jpg", None, 134, label, temple_length_mm=145)
                  for i, label in enumerate(cases)}
        engine = SimpleNamespace(root=self.root, frames=frames, run=Mock(),
                                 vision=SimpleNamespace(studio=SimpleNamespace(hardware="mock")))
        with TestClient(create_app(engine)) as client:
            products = client.get("/api/catalog").json()["frames"]
            for product in products:
                pid = product["pid"]
                label = frames[pid].label
                kind = cases[label]
                with self.subTest(label=label):
                    self.assertEqual(product["label"], label)
                    self.assertEqual(product["label_kind"], kind)
                    self.assertEqual(product["temple_length_mm"], 145)
                    # A stale renderer band must never supersede the catalogue.
                    fit = dict(source="catalog", width_mm=134, face_estimate_mm=137.5, band="Wide")
                    engine.run.return_value = dict(session=pid, results=[dict(pid=pid, passed=True, fit=fit)])
                    response = client.post("/api/try?ids=" + pid, content=b"demo").json()["results"][0]
                    result = response["fit"]
                    self.assertEqual(result["catalogue_label"], label)
                    self.assertEqual(result["band"], label if kind == "band" else None)
                    self.assertEqual(product["band"], result["band"])
                    evidence = response["evidence"]
                    self.assertEqual(evidence["fit"]["catalogue_width_mm"], 134)
                    self.assertEqual(evidence["fit"]["catalogue_temple_length_mm"], 145)
                    self.assertEqual(evidence["fit"].get("catalogue_label"), label)
                    self.assertEqual(evidence["fit"].get("catalogue_band"), result["band"])
                    self.assertEqual(evidence["fit"]["face_estimate_mm"], 137.5)
                    self.assertNotIn("wearer_band", evidence["fit"])
                    self.assertEqual("size" in evidence["eligible_actions"], kind == "band")
                    action = client.post("/api/action", json=dict(session=pid, pid=pid, action="size"))
                    self.assertEqual(action.status_code, 200 if kind == "band" else 403)
