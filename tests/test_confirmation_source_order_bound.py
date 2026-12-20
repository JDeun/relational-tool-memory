import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_bound as m


class TestBound(unittest.TestCase):
    def test_risks(self):
        np.testing.assert_allclose(m.query_risk(0), [2 / 9 + 0.04, 0.04 + 2 / 9])
        np.testing.assert_allclose(m.query_risk(1), [1 / 3 + 0.04, 1 / 9 + 0.04])
        self.assertEqual(m.choose(0.33)[0], -1)
        self.assertEqual(m.choose(0.34)[0], 0)
        with self.assertRaises(ValueError):
            m.choose(1.1)

    def test_equalizer(self):
        p = float(m.LEAST)
        act, risk = m.choose(p)
        self.assertEqual(act, 0)
        np.testing.assert_allclose(risk - m.OPT, 0.034225)
        self.assertGreater((m.SKIP - m.OPT) @ [1 - p, p], 0.034225)

    def test_posterior(self):
        for p in (0, 0.25, 0.445, 1):
            before, neg, pos = m.posterior(p)
            np.testing.assert_allclose(0.75 * neg + 0.25 * pos, before)
            np.testing.assert_allclose(pos.sum(), 1)
        with self.assertRaises(ValueError):
            m.posterior(-0.01)

    def test_identifiability(self):
        c = np.zeros((4, 6), int)
        strings = np.array(["a", "a", "b", "b"])[:, None, None]
        weights = np.array([[0.25] * 4, [0.5, 0, 0, 0.5]])
        n, mass = m.identical(c, strings, weights)
        self.assertEqual(n, 1)
        np.testing.assert_array_equal(mass, 0.5)
        strings[0] = "c"
        with self.assertRaises(AssertionError):
            m.identical(c, strings, weights)
