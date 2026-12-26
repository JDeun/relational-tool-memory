"""Directly enumerate all threshold intervals on a small, tied example."""

import json
import unittest

import numpy as np
import rtm_trust_receipt_sweep as m


class SweepTests(unittest.TestCase):
    def test_boundaries(self):
        change = np.array([[0.0, -3, 1, 3, -1, 0, 1], [0.0, 3, 1, -2, 1, 2, 0]])
        ev = m.events(change)
        self.assertEqual([t for t, _ in ev], [3, 2, 1])
        slope = (
            np.random.default_rng(1525)
            .integers(-90, 90, (change.size, 7))
            .astype(object)
        )
        actual = m.sweep(slope, ev)
        for j, t in enumerate([4.0, 3.0, 2.0, 1.0]):
            g = m.group(change, t)
            expected = sum(max(slope[g.ravel() == i].sum(0)) for i in range(5))
            self.assertEqual(actual[j], expected)
            np.testing.assert_array_equal(g, m.group(change, t - 0.25))
        self.assertEqual(m.events(np.zeros((2, 3))), [])

    def test_joint(self):
        rng = np.random.default_rng(1526)
        p = rng.random((2, 3, 5))
        y = rng.integers(2, size=p.shape)
        v = rng.random((2, 3, 2, 5, 4))
        x = rng.integers(-3, 4, size=v.shape[:-1]).astype(float)
        proof = m.s.solve(p, y, v, m.group(x, np.log(2.0)), 5, steps=12)
        out = m.evaluate(p, y, v, x, proof, limit=0)
        json.dumps(out, allow_nan=False)
        cap = out["history"][0]["upper"]["gain"]
        for t in (1.0, 2.0, 3.0, 4.0):
            g = m.group(x, t)
            result = m.s.solve(p, y, v, g, 5, steps=12)
            self.assertLessEqual(result["lower"]["gain"], cap + 1e-12)
