import unittest
from math import exp, lgamma

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_unrelated as study


class TestIrrelevantPrior(unittest.TestCase):
    def test_gamma_reference(self):
        n = 11
        k = np.array([0.0, 1.75, 5.5, 9.0, 11.0])
        predicted = study.posterior(n, k)

        def B(a, b):
            return exp(lgamma(a) + lgamma(b) - lgamma(a + b))

        for i, old, recent in np.ndindex(5, 9, 5):

            def mass(z, old=old, recent=recent):
                a = 1 + z + recent
                b = 1 + n - z + 4 - recent
                return (
                    0.6 * B(a + old, b + 8 - old)
                    + 0.2 * B(a + 8 - old, b + old)
                    + 0.2 / 256 * B(a, b)
                )

            yes, no = mass(k[i]), mass(n - k[i])
            self.assertAlmostEqual(
                predicted[i, old, recent], yes / (yes + no), places=13
            )

    def test_endpoints(self):
        self.assertLess(study.audit(12), 1e-12)
        with self.assertRaises(ValueError):
            study.posterior(3, np.array([1.0]), (0.8, 0.2, 0.1))

    def test_laws(self):
        w = study.law(9, study.RATES, study.REGIMES)
        np.testing.assert_allclose(
            w[3].sum((1, 3)) @ np.arange(9), 8 * (0.25 + 0.5 * np.array(study.RATES))
        )
        p = np.full((11, 10, 32), 0.5)
        s = study.candidate(p, np.arange(32) % 2, w)
        np.testing.assert_allclose(s[..., 0, 3], 0.1356)
        np.testing.assert_allclose(s[..., 1, 3], 0.25)
