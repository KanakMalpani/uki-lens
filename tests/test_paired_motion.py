"""CPU-only checks for local motion fitting, with no model or photos required."""
import unittest

import numpy as np

from eval.paired_motion import LIMIT, SPLITS, check, geometry, solve, summarize


class PairedMotionTests(unittest.TestCase):
    def test_disjoint_subjects_and_images(self):
        rows = [dict(split=s, person=s, id=s, front_hash=s+"f", side_hash=s+"s") for s in SPLITS]
        check(rows)
        for update in (dict(person="train"), dict(side_hash="trainf"), dict(id="test")):
            with self.assertRaises(ValueError):
                check([rows[0], rows[1] | update, rows[2]])

    def test_geometry_is_independent_of_image_placement_and_scale(self):
        p = np.random.default_rng(31).normal(size=(478, 3)) * 30
        p[10], p[152] = [0, -150, 0], [0, 150, 0]
        for yaw in (53., -47.):
            np.testing.assert_allclose(geometry(p, yaw), geometry(1.3*p + 43, yaw))
        with self.assertRaises(ValueError):
            geometry(p * 0, 50.)

    def test_bounded_and_balanced_by_subject(self):
        jac = np.eye(2) * .001
        samples = [(i, jac, np.array([.01, -.005])) for i in range(3)]
        samples.append((3, jac, np.array([-.004, .002])))
        result = solve(samples)
        self.assertTrue(np.all(abs(result) <= LIMIT))
        self.assertGreater(result[0], 0)
        self.assertLess(result[1], 0)
        np.testing.assert_allclose(solve(samples + [samples[-1]]*4), result)
        with self.assertRaises(ValueError):
            solve(samples[:2])

    def test_report_excludes_missing_observations_from_both_means(self):
        report = summarize([[[.01, .02, 5], [.03, .01, 4]]], 3, 2)
        self.assertEqual(report["baseline_valid"], 2)
        self.assertEqual(report["matched"], 1)
        self.assertEqual(report["baseline"]["eye_mae"], .02)
        self.assertEqual(report["candidate"]["yaw_mae_deg"], 4)
        self.assertNotIn("candidate", summarize([], 3, 2))
