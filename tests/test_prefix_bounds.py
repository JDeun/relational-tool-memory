"""Check the envelope against all labels using explicit stable and reversed branches."""

import unittest
from itertools import product

import numpy as np
import rtm_prefix_bounds as b


class Bounds(unittest.TestCase):
    def test_all_label_vectors(self):
        rng = np.random.default_rng(5881)
        p = rng.random((2, 3, 6))
        m = rng.random(p.shape) < 0.5
        v = b.bounds(p, m)
        pre = 0.75 * p + 0.25 * (1 - p)
        vals = []
        for label in product((0, 1), repeat=6):
            y = np.array(label)
            stay = (np.where(m, p, pre) - y) ** 2
            flip = (np.where(m, 1 - p, pre) - (1 - y)) ** 2
            cost = (0.75 * stay + 0.25 * flip + 0.04 * m).mean(-1)
            vals.append(cost[:, 1:] - cost[:, :1])
        np.testing.assert_allclose(np.min(vals, axis=0), v["lower"], atol=1e-14)
        np.testing.assert_allclose(np.max(vals, axis=0), v["upper"], atol=1e-14)

    def test_equal_arms_and_changed_inspections(self):
        p = np.full((3, 48), 0.5)
        mask = np.zeros_like(p, dtype=bool)
        mask[-1, :12] = True
        v = b.bounds(p, mask)
        for key in ("upper", "lower"):
            np.testing.assert_allclose(v[key], [0, 0.01])
        np.testing.assert_array_equal(v["changedChecks"], [0, 12])
        np.testing.assert_array_equal(v["reachableMean"], [False, True])
        with self.assertRaises(ValueError):
            b.bounds(p, mask.astype(int))
