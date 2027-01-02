"""Small synthetic checks, distinct from the registered synthetic grid."""

import unittest

import numpy as np
from rtm_repair_memodaydory_couple import compressed, context, fixed, scalar, toy
from rtm_repair_memodaydory_couple_audit import counts, exact, reference


class Couple(unittest.TestCase):
    def test_rational(self):
        for x, z, p in ((-7, 3, 9), (1, 5, 0), (9, -2, 5), (5, 5, 5)):
            for f in (False, True):
                self.assertEqual(scalar(x, z, p, fixed=f) + x + z, exact(x, z, p, f))
        self.assertEqual(toy(5, -5, 4, 4), [0, 0])

    def test_signed_contrast(self):
        rng = np.random.default_rng(967)
        for n, h, k, m in ((2, 4, 3, 5), (3, 16, 2, 4), (1, 1, 2, 1)):
            x, d, a, w, c, b, y = [
                rng.normal(size=s) for s in ((n, h), (h, k), (m, h), h, m, m, (n, 4, k))
            ]
            out = compressed(fixed(d, a, w), context(x, d, a), c, b, y, 0.1)
            full = reference(x, d, a, w, c, b, y, 0.1)
            np.testing.assert_allclose(
                out + (x @ w)[:, None], full, atol=1e-12, rtol=1e-12
            )

    def test_bad_square(self):
        args = (np.ones((1, 1)), np.ones((2, 1)), np.ones(1), 3)
        profile = (np.zeros((2, 1)), np.ones((2, 2)), -np.ones((2, 1)))
        for eps in (0.1, 0):
            with self.assertRaises((ValueError, ArithmeticError)):
                compressed(
                    args, profile, np.ones(2), np.zeros(2), np.zeros((2, 2, 1)), eps
                )

    def test_budget(self):
        self.assertIsNone(counts(2, 4, 4)["pairBreakEvenContexts"])
        with self.assertRaises(ValueError):
            counts(8, 3, 0)
        t = counts(32, 3, 4)
        self.assertEqual(t["pairFolded"], 32 * 8 + 2 * (9 + 12 + 3))
        self.assertEqual(t["pairNative"], 2 * 32 * 8)
