"""R1853. Test all cuts, tied ratios, vanishing value and constant policies."""

import unittest
from decimal import Decimal, localcontext

import numpy as np
import rtm_trust_analog_allocate_bound as study


class Sweep(unittest.TestCase):
    def test_all(self):
        rng = np.random.default_rng(185301)
        for _ in range(20):
            x = rng.integers(0, 4, 40).astype(float)
            z = rng.integers(0, 4, 40).astype(float)
            h, r = rng.random((2, 40))
            w = rng.dirichlet(np.ones(40))
            row = study.sweep(x, z, h, r, w)
            # Compare cross-products directly. Dividing then multiplying
            # at a threshold can round it just below the strict boundary.
            a = [Decimal.from_float(float(u)) for u in x - 1e-15]
            b = [Decimal.from_float(float(u)) for u in z]
            costs = []
            with localcontext() as ctx:
                ctx.prec = 200
                for u, v in [(Decimal(0), Decimal(1)), *zip(a, b, strict=True)]:
                    if v > 0 and u >= 0:
                        mask = [l * v > u * t for l, t in zip(a, b, strict=True)]
                        costs.append(w @ np.where(mask, h, r))
            self.assertAlmostEqual(row["threshold"], min(w @ h, w @ r, *costs))
            self.assertAlmostEqual(row["free"], w @ np.minimum(h, r))

    def test_tie(self):
        x = np.ones(2)
        row = study.sweep(x, x, x - [0, 1], x - [1, 0], x / 2)
        self.assertEqual(row["threshold"], 0.5)
        self.assertEqual(row["free"], 0.0)
        self.assertEqual(row["thresholdCount"], 2)
