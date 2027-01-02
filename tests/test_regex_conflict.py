import unittest

import numpy as np
import rtm_regex_conflict as v


class Conflict(unittest.TestCase):
    def test_equal_endpoints_and_single_action(self):
        p = np.array([0.2, 0.7, 0.9])
        cost = np.array([[0.0, 1.0], [1.0, 0.0]])
        for x, y, c in ((p, p, cost), (p, 1 - p, cost[:, :1])):
            half, full, _ = v.resolve(x, y, c)
            np.testing.assert_allclose(half, 0, atol=1e-12)
            np.testing.assert_allclose(full, 0, atol=1e-12)

    def test_asymmetric_prior(self):
        cost = np.array([[0.0, 1.0], [0.25, 0.0]])
        p = np.array([1.0])
        q = np.array([0.0])
        half, full, w = v.resolve(p, q, cost)
        self.assertAlmostEqual(half[0], 0.125)
        self.assertAlmostEqual(full[0], 0.2)
        self.assertAlmostEqual(w[0], 0.2)
        self.assertLess(v.check_grid(p, q, cost, full, n=512), 0.001)
        with self.assertRaises(ArithmeticError):
            v.check_grid(p, q, cost, half, n=128)

    def test_reversal_and_cost_scaling(self):
        with np.load(v.DEST.with_suffix(".npz")) as d:
            h, a, _ = v.resolve(d["no"], d["yes"], d["costs"])
            np.testing.assert_allclose(
                d["values"], np.stack([h, a]), rtol=0, atol=1e-12
            )
            counts = []
            for horizon in d["horizons"]:
                counts.append(
                    (horizon * d["values"] > float(d["price"]) + 1e-12).sum(axis=-1)
                )
            np.testing.assert_array_equal(np.stack(counts, axis=-1), d["counts"])
