"""Synthetic inner scale and exclusion tests."""

import unittest

import numpy as np
import rtm_repair_memodaydory_nested as g


class Nested(unittest.TestCase):
    def test_soft_gate(self):
        h = np.eye(8)
        a = np.array([0.3, 0.1, -0.3, 0.15, 0.0, 0.0, 0.9, -0.6])
        r = np.array([0.03, 0.04, -0.8, 0.2])
        z = g.scaled(a, a, r, h, 0.04)
        self.assertEqual(z["gate"].tolist(), [True, True, False, False])
        self.assertAlmostEqual(z["a"][1], 0.03)
        self.assertLess(z["a"][3], 0)
        self.assertFalse(g.scaled(a, a, r, h, 0.0)["a"].any())

    def test_exclusion(self):
        rng = np.random.default_rng(771233)
        layout = rng.permutation(32).reshape(8, 4)
        y = rng.random((8, 8)) > 0.5
        x = {
            "states": rng.normal(size=(8, 34, 8, 7)),
            "margin": rng.normal(size=(8, 8)),
        }
        z = g.plan(x, layout, y)
        rows = g.prev.row_order(layout)
        self.assertTrue(g.audit(z, y.ravel()[rows])["parity"])
        y.ravel()[rows[2, ::2]] ^= True
        other = g.plan(x, layout, y)
        for k, v in z.items():
            np.testing.assert_array_equal(v[2], other[k][2])
