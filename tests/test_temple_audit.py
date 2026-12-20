"""Synthetic off-line controls for the catalogue side-panel audit."""
from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

import cv2 as cv
import numpy as np

from eval.temple_audit import audit, main, openings
from tryon.catalog import catalog
from tryon.temple import panel_for


class SideProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        # A made-up studio side with a vertical perforated plate and one arm.
        photo = np.full((1024,1024,3), 255, np.uint8)
        photo[225:790,744:850] = 60
        photo[452:511,90:889] = 45
        solid = photo.copy()
        for x in (760,781,802,823):
            for y in [*range(247,450,20), *range(523,770,20)]:
                photo[y-6:y+6,x-4:x+4] = 255
        for pid, side in (("11",photo), ("12",solid), ("13",None)):
            folder = self.root / "PID" / pid
            folder.mkdir(parents=True)
            self.assertTrue(cv.imwrite(str(folder/"front.png"),solid))
            if side is not None:
                self.assertTrue(cv.imwrite(str(folder/"temple.png"),side))
        _, self.frames = catalog(self.root)
        # Only the front outline is a fixture. Use the real side reader, cache,
        # resampling, hinge detection and projection on both left and right.
        opacity = np.zeros((256,720),np.float32)
        opacity[:,60:660] = 1
        self.enterContext(patch("eval.temple_audit.cutout",return_value=(None,opacity)))

    def test_reference_and_controls_at_four_angles(self):
        evidence = audit(self.frames, "11")
        self.assertTrue(evidence["passed"], evidence)
        self.assertEqual((evidence["products"],evidence["side_files"]), (3,2))
        self.assertEqual((evidence["candidates"],evidence["panels"]), (1,1))
        self.assertTrue(evidence["reference_matched"])
        self.assertEqual(set(evidence["minimum_openings_by_angle"]), {"-24","24","-32","32"})
        self.assertGreaterEqual(min(evidence["minimum_openings_by_angle"].values()),16)
        self.assertFalse(audit(self.frames,"12")["passed"])

    def test_foreign_path_duplicate_and_unrelated_cached_panel_fail(self):
        reference = self.frames["11"]
        foreign = replace(self.frames["12"],temple=reference.temple)
        self.assertIn("foreign_source",audit({**self.frames,"12":foreign})["issues"])
        with patch("eval.temple_audit.panel_for", return_value=panel_for(reference)):
            self.assertEqual(audit(self.frames)["issues"]["unsupported_panel"],2)
        self.frames["12"].temple.write_bytes(reference.temple.read_bytes())
        self.assertIn("duplicate_panel",audit(self.frames)["issues"])

    def test_changed_arm_or_sealed_projection_cannot_pass(self):
        source = self.frames["11"]
        actual = panel_for(source)
        wrong = replace(actual,arm=np.zeros_like(actual.arm))
        with patch("eval.temple_audit.panel_for",return_value=wrong):
            self.assertIn("source_mismatch",audit({"11":source})["issues"])
        with patch("eval.temple_audit.place_panel",return_value=None):
            self.assertEqual(audit(self.frames)["issues"]["sealed_projection"],4)
        with patch("eval.temple_audit.panel_for",return_value=None):
            self.assertIn("candidate_missing",audit(self.frames)["issues"])

    def test_background_and_painted_dots_are_not_holes(self):
        strip = np.ones((100,30,4),np.float32)
        strip[10:20,:,3] = 0
        strip[10:20,:,:3] = 0
        strip[40:55,10:13,:3] = 255
        self.assertEqual(openings(strip),(0,0))
        strip[0,0,3] = np.nan
        with self.assertRaises(ValueError):
            openings(strip)

    def test_cli_omits_unknown_reference_and_file_paths(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--data",str(self.root),"--reference-pid","private-reference"]),1)
        report = output.getvalue()
        self.assertIn("missing_reference",json.loads(report)["issues"])
        self.assertNotIn("private-reference",report)
        self.assertNotIn(self.root.name,report)
