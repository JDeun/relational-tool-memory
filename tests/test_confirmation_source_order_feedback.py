import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_feedback as m


class TestFeedback(unittest.TestCase):
    def test_small_exhaustive(self):
        for k in range(5):
            risk = np.zeros((3, 2))
            for seq in product((0, 1), repeat=2 * k):
                a, b = seq[:k], seq[k:]
                weight = np.array([0.25**k, 0.5**k if a == b else 0])
                data = np.array([a, b], int).T
                for i, d in enumerate((data, data[-1:])):
                    risk[i] += weight * m.recompute(d)[2:4]
                h = m.binomial(k, 0.5)
                prob = 1 / (1 + h[sum(a)]) if sum(a) == sum(b) else 0.0
                risk[2] += weight * m.bound.choose(prob)[1]
            np.testing.assert_allclose(risk, m.conditional(k)[:3], rtol=0, atol=1e-12)

    def test_broken_then_repaired(self):
        e = m.restore(3)
        self.assertEqual(len(e), 12)
        np.testing.assert_array_equal(e[:, 4], 0)
        self.assertEqual((e[:, 3] > 0).sum(), 6)

    def test_input(self):
        for d in (np.ones(2), np.array([[0, 2]])):
            with self.assertRaises(ValueError):
                m.recompute(d)
        with self.assertRaises(ValueError):
            m.prior(3, 4)

    def test_nonpaired_margins_have_information(self):
        np.testing.assert_allclose(m.counts(1), m.paired(1))
        self.assertLess(m.counts(4).mean(), m.paired(0).mean())
        self.assertLess(m.paired(4).mean(), m.counts(4).mean())
