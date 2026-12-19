import unittest
from fractions import Fraction as F

import numpy as np
import rtm_carry_online_budget_confirmation_integer as f


class TestInteger(unittest.TestCase):
    def test_independent_fraction(self):
        theta = [f.T // 4, 2 * f.T, -f.T]
        z = np.array([1.0, 0.0, 0.5, 1.0, 0.25, 0.5, 1.0])
        for label in (0, 1):
            for sign in (1, -1):
                row = z if sign > 0 else 1 - z
                p, o, x, m, l, r, w = map(F, row)
                ans = f.totals(
                    *(np.array([v]) for v in row[:4]),
                    np.array([label]),
                    row[4:6, None],
                    row[6:],
                    theta,
                )
                delta = (o - p, x - o, m - o)
                for v, num in zip(f.VERTICES, ans, strict=True):
                    u = sum(d * F(a, f.T) for a, d in zip(theta, delta, strict=True))
                    q = sum(d * a for a, d in zip(v, delta, strict=True))
                    gain = (p - label) ** 2 - (min(1, max(0, p + q)) - label) ** 2
                    self.assertEqual(
                        (gain + (q - u) ** 2) * w * (l + r), F(num, f.Q**4 * f.T**2)
                    )

    def test_floor(self):
        for v, out in zip(
            [0.1, 0.75, 1.0, 0.0],
            f.quantize(np.array([0.1, 0.75, 1.0, 0.0])),
            strict=True,
        ):
            self.assertTrue(0 <= F(v) - F(int(out), f.Q) < F(1, f.Q))
        with self.assertRaises(ValueError):
            f.quantize(np.array([-1.0]))

    def test_large_accumulation(self):
        x = np.ones(1000)
        ans = f.totals(x, 1 - x, x, x, x, np.stack([x, x]), x, [2 * f.T] * 3)
        self.assertGreater(max(ans), 2**120)
        self.assertEqual(F(f.certify(ans, 1000)["allowance"]), F(60000, f.N * f.Q))
