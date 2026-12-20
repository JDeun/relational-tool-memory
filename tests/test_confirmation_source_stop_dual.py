import unittest
from fractions import Fraction
from itertools import combinations

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_dual as m


def exact_breakpoints(costs, prior, cap):
    """Brute-force every pairwise axis intersection with rational arithmetic."""
    rows = costs.tolist()
    starts = [(1 - prior) * x + prior * y for x, y in rows]
    best = min(starts)
    for axis in range(2):
        slopes = [row[axis] - cap for row in rows]
        for i, j in combinations(range(len(rows)), 2):
            if slopes[i] == slopes[j]:
                continue
            step = (starts[j] - starts[i]) / (slopes[i] - slopes[j])
            if step >= 0:
                value = min(a + step * b for a, b in zip(starts, slopes, strict=True))
                best = max(best, value)
    return float(best)


class StopDual(unittest.TestCase):
    def test_one_binding_cap_and_zero_baseline(self):
        p = np.array([0, 0.75, 0.25, 1, 2 / 3, 0])
        # At most a quarter of the mixture can use the second choice.
        actual = m.dual([[0, 0], [-4, 2]], p, 0.5)
        np.testing.assert_allclose(
            actual, np.minimum(0, (-4 + 6 * p) / 4), atol=1e-15, rtol=0
        )
        np.testing.assert_array_equal(m.dual([[0, 0]], p, 0.5), 0)
        self.assertEqual(actual.shape, p.shape)
        self.assertEqual(actual.dtype, np.float64)

    def test_opposing_tradeoffs_and_reversal(self):
        # Feasible endpoints on the improving edge are (-5,1) and (1,-5).
        costs = np.array([[-8, 4], [0, 0], [4, -8], [4, -8], [1, 1]])
        priors = np.linspace(0, 1, 17)
        expected = np.minimum(-5 + 6 * priors, 1 - 6 * priors)
        got = m.dual(costs, priors, 1)
        np.testing.assert_allclose(got, expected, atol=1e-14, rtol=0)
        np.testing.assert_allclose(m.dual(costs[::-1, ::-1], 1 - priors, 1), got)
        np.testing.assert_allclose(
            m.dual(costs * 1e-9, priors, 1e-9), got * 1e-9, atol=1e-22, rtol=0
        )

    def test_rational_breakpoint_enumeration_and_flat_slopes(self):
        rng = np.random.default_rng(27)
        priors = [
            Fraction(0),
            Fraction(2, 9),
            Fraction(1, 2),
            Fraction(6, 7),
            Fraction(1),
        ]
        for cap in (Fraction(1, 3), Fraction(2), Fraction(15)):
            for _ in range(4):
                costs = np.vstack(
                    ([0, 0], [2, -1], [-3, 2], rng.integers(-6, 7, (6, 2)))
                )
                ref = [exact_breakpoints(costs, p, cap) for p in priors]
                got = m.dual(costs, np.array(priors, float), float(cap))
                np.testing.assert_allclose(got, ref, atol=1e-13, rtol=0)

    def test_malformed_inputs(self):
        args = [[[0, 0], [1, -1]], [0.2, 0.7], 0.01]
        for i, bad in (
            (0, [[1, -1]]),
            (0, [0, 0]),
            (0, [[0, 0, 0]]),
            (0, [[0, 0], [0, np.inf]]),
            (1, 0.2),
            (1, [-0.1]),
            (1, [1.2]),
            (1, [np.nan]),
            (2, 0),
            (2, -1),
            (2, np.inf),
            (2, [1]),
        ):
            trial = args.copy()
            trial[i] = bad
            with self.subTest(i=i), self.assertRaises(ValueError):
                m.dual(*trial)


if __name__ == "__main__":
    unittest.main()
