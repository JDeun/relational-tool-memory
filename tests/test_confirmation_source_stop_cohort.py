import unittest
from fractions import Fraction
from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_cohort as s


class TestCohort(unittest.TestCase):
    def test_uniform(self):
        mismatch = Fraction()
        for i, j in np.ndindex(9, 5):
            mass = Fraction(comb(8, i) * comb(4, j), 13 * comb(12, i + j))
            side = (i - 4) * (j - 2)
            mismatch += mass * (Fraction(1, 2) if not side else int(side < 0))
        self.assertEqual(mismatch, Fraction(5, 22))
        np.testing.assert_allclose(
            s.disagreement(np.array([0.0, 0.5, 1.0])), [0.0, 0.5, 0.0]
        )
        self.assertAlmostEqual(s.mapping(8)[0], float(mismatch), places=14)

    def test_exact_calibration(self):
        for n in (8, 32, 128):
            _, mean, idx = s.mapping(n)
            for k in range(n + 1):
                w = [(25 + 3 * i) ** k * (85 - 3 * i) ** (n - k) for i in range(21)]
                scaled = Fraction(sum(i * v for i, v in enumerate(w)), sum(w))
                self.assertNotEqual(scaled % 1, Fraction(1, 2))
                self.assertEqual(idx[k], round(scaled))
                self.assertAlmostEqual(mean[k], float(scaled / 20), places=13)

    def test_independent_law(self):
        p = s.law(8, np.array([0.5]))
        np.testing.assert_allclose(
            p, np.broadcast_to(p[0, 0], p.shape), rtol=0, atol=1e-14
        )
        with self.assertRaises(ValueError):
            s.binom(3, np.array([2.0]))

    def test_reversed_prior(self):
        x = np.array([0.0, 1.0, 3.5, 8.9, 9.0])
        v = s.likelihood(x, 9)
        for r, m in ((0.0, "stay"), (0.2, "mix")):
            np.testing.assert_allclose(
                s.posterior(v, r), s.pop.forecasts(x, 9, m), rtol=0, atol=1e-14
            )
        idx = np.zeros(s.trial.MASK.shape, int)
        idx[s.trial.MASK] = np.arange(len(s.D))
        np.testing.assert_allclose(
            s.posterior(v, 1.0),
            s.posterior(v, 0.0)[:, idx[s.D, 8 - s.I, s.J]],
            atol=1e-14,
            rtol=0,
        )

    def test_synthetic_context(self):
        p = np.zeros((2, 3, 2, 7, 21))
        p[..., 4] = 1
        h = np.random.default_rng(1).uniform(size=(2, 21, 2))
        a = s.score(h, h[:, 4], h, p)
        self.assertEqual(a.shape, (2, 3, 2, 7, 7))
        for j in (1, 2, 3, 5):
            np.testing.assert_allclose(a[..., 0], a[..., j], rtol=0, atol=1e-14)

    def test_adoption(self):
        x = np.full((2, 3, 2, 3, 2, 7, 7), 0.5)
        x[..., 0] -= 0.02
        np.testing.assert_array_equal(s.gates(x), True)
        x[0, 1, 1, 1, 1, 4, 0] = 0.6
        np.testing.assert_array_equal(s.gates(x)[0, 1, 1], [True, True, True, False])
