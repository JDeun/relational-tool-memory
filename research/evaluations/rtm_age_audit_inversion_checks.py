"""Small exhaustive checks of evidence restrictions and lower bounds."""

import unittest
from itertools import combinations

import numpy as np
import rtm_age_audit_inversion as study


class EvidenceTests(unittest.TestCase):
    def test_count(self):
        v = np.array([0, 4, 1, 4, 2])
        for target in range(-1, 14):
            best = next(
                (
                    n
                    for n in range(len(v) + 1)
                    if any(sum(c) >= target for c in combinations(v, n))
                ),
                None,
            )
            self.assertEqual(study.required(v, target), best)

    def test_strict(self):
        base, low = study.limits(
            np.array([4, 2, 3]),
            np.array([3, 3, 1]),
            np.array([2, 0, 4]),
            np.array([0.25, 0.5, 0.125]),
            0.5,
        )
        np.testing.assert_array_equal(base, [3, 2, 1])
        np.testing.assert_array_equal(low, [2, 2, 1])

    def test_clean_boundary(self):
        v = np.full((64, 64, 2), study.cap.UNIT, dtype=np.int64)
        w = v.copy()
        w[0, :3, 0] = 0
        w[1, :, 1] = 0
        r = study.panel(v, w, {"a": v})["a"]
        self.assertEqual((r["minSites"], r["minHistories"]), (3, 1))
        self.assertEqual(r["worst"], 0)
        self.assertFalse(r["excluded"])
        w[0, 2, 0] = study.cap.UNIT
        r = study.panel(v, w, {"a": v})["a"]
        self.assertIsNone(r["minSites"])
        self.assertTrue(r["excluded"])
