import json
import unittest

from eval.optical_audit import audit


def triple(passed=True):
    views = [dict(yaw=y, rim_connected=1, rim_visible=.9, final_cosine=.7,
                  portrait_cosine=.8, hinge_overlap_px=1, arm_px=12,
                  ear_contact="ear", ear_gap_px=3) for y in (0, -24, 24)]
    return dict(passed=passed, seconds=1, paise=1, views=views)


class OpticalAuditTests(unittest.TestCase):
    def test_match_by_case_exclude_lost_and_recovered(self):
        before = {"private.jpg": triple(), "lost": triple(), "new": triple(False)}
        after = {"new": triple(), "lost": triple(False), "private.jpg": triple()}
        after["private.jpg"]["views"][1].update(
            yaw=-16, rim_connected=.95, rim_visible=.99, final_cosine=.65,
            portrait_cosine=.77, hinge_overlap_px=0, arm_px=11, ear_gap_px=3.1)
        report = audit(before, after)
        self.assertNotIn("private.jpg", json.dumps(report))
        self.assertEqual((report["accepted_triples"], report["regressed"], report["recovered"]), (1, 1, 1))
        right = report["by_view"]["right"]
        for key, worst in dict(yaw_error_deg=8, rim_connected=.05, rim_visible=0,
                               final_cosine=.05, portrait_cosine=.03).items():
            self.assertEqual(right[key]["worst_degradation"], worst)
        for key in ("weak_turn", "detached_hinge", "short_arm", "ear_gap_over_3px"):
            self.assertEqual(right[key]["newly_failed"], 1)
        self.assertNotIn("weak_turn", report["by_view"]["front"])

    def test_boundaries_and_missing_evidence(self):
        before, after = {i: triple() for i in range(3)}, {i: triple() for i in range(3)}
        before[0]["views"][2].update(yaw=16, ear_gap_px=4)
        after[0]["views"][2].update(yaw=16, ear_gap_px=4)
        after[1]["views"][2].update(yaw=17, ear_contact="estimated", ear_gap_px=9)
        before[2]["views"][2].update(ear_contact="hair")
        for i, value in enumerate((None, float("nan"), False)):
            before[i]["views"][2]["rim_visible"] = value
        left = audit(before, after)["by_view"]["left"]
        self.assertEqual(left["weak_turn"], dict(matched=3, before=1, after=1, newly_failed=0))
        self.assertEqual(left["ear_gap_over_3px"], dict(matched=1, before=1, after=1, newly_failed=0))
        self.assertIsNone(left["rim_visible"]["worst_degradation"])
        self.assertEqual(left["yaw_error_deg"]["degraded"], 1)

    def test_requires_identical_nonempty_manifest(self):
        for first, second in (({}, {}), ({"a": triple()}, {"b": triple()})):
            with self.assertRaises(ValueError):
                audit(first, second)
