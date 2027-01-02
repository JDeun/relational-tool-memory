import unittest
from fractions import Fraction

import numpy as np
import rtm_carry_online_budget_confirmation_source_hazard as m


class HazardChecks(unittest.TestCase):
    def test_law(self):
        for s in [Fraction(0), *m.RISKS, Fraction(1)]:
            self.assertEqual(m.probability(s), float(m.audit(s)))
        with self.assertRaises(ValueError):
            m.probability(-1)

    def test_posterior(self):
        for n in m.SIZES:
            w, h, s = m.posterior(n)
            self.assertEqual(w.shape, (2, n + 1))
            self.assertTrue((np.diff(h) >= 0).all())
            np.testing.assert_allclose(w.mean(0) @ h, 0.5, atol=1e-12, rtol=0)
            self.assertTrue(((s >= 0.125) & (s <= 0.2)).all())

    def test_known_hazard(self):
        true = Fraction(1, 8)
        law = m.shift.population(3, true)
        x, _, flip = m.evaluate(3, law, float(true), np.ones(1))
        np.testing.assert_allclose(x[1:], 0, atol=1e-12)
        self.assertEqual(flip.tolist(), [[False, False, False, True]])
        y, _, _ = m.evaluate(3, law, 0.25, np.ones(1))
        self.assertGreater(y[3], 0)
        self.assertEqual(y[4], 1)
