"""R2410. Verify continuous sweep including singleton ties and unused records."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_carry_online_current_rank_sweep as sweep


class Envelope(unittest.TestCase):
    def test_three_way_tie(self):
        events = sweep.envelope([1.0, 0.0, 0.5], [-1.0, 1.0, 0.0])
        self.assertEqual(events, [(0, 0, 0), (Fraction(1, 2), 2, 1), (1, 1, 1)])

    def test_endpoints_and_duplicates(self):
        self.assertEqual(
            sweep.envelope([0.0, 0.0, -1.0, -1.0], [1.0, 0.0, 2.0, 2.0]),
            [(0, 1, 0), (Fraction(1, 2), 0, 0), (1, 3, 3)],
        )

    def test_exhaustive(self):
        rng = np.random.default_rng(2410)
        n = 25
        a, b = rng.integers(-4, 5, (2, n, 4)).astype(float)
        stop = np.arange(n) % 4
        weight = np.full(n, 1 / n)
        values = rng.random((n, 4, 3))
        first, last, labels, out = sweep.sweep(a, b, stop, values, weight)
        self.assertEqual(len(out), 2 * len({x for x, _ in labels}) - 1)
        for (lo, hi), v in zip(labels, out, strict=True):
            x = (lo + hi) / 2
            z = a * x.denominator + b * x.numerator
            z[np.arange(4) > stop[:, None]] = -np.inf
            j = 3 - z[:, ::-1].argmax(1)
            np.testing.assert_allclose(
                v[:-1], values[np.arange(n), j].sum(0), atol=1e-13, rtol=0
            )
            self.assertAlmostEqual(v[-1], np.mean(first != j))
            if x == 0:
                np.testing.assert_array_equal(j, first)
            if x == 1:
                np.testing.assert_array_equal(j, last)


if __name__ == "__main__":
    unittest.main()
