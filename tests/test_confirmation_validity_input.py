import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_validity_input as m


class ValidityInput(unittest.TestCase):
    def test_observable_only(self):
        w, v = m.worlds(80, 90)
        e, c, r, q = m.BITS
        x = m.rows(e, v)
        np.testing.assert_array_equal(x[:, c == 0], x[:, c == 1])
        np.testing.assert_array_equal(x[0, q == 0], x[0, q == 1])
        np.testing.assert_allclose(w[c == 1].sum(), 0.5)
        np.testing.assert_array_equal(x[1], x[3])
        self.assertTrue((x[1, r != q] != x[2, r != q]).any())

    def test_bayes_and_contradiction(self):
        w, v = map(np.stack, zip(*(m.worlds(*p) for p in m.LEVELS), strict=True))
        _, _, risk, _ = m.validate(w, v, m.rows(m.BITS[0], v))
        np.testing.assert_allclose(risk[:, 0], [0.2275, 0.2275, 0.16, 0.16])
        np.testing.assert_array_equal(v[1::2, 0], v[1::2, 1])
        self.assertAlmostEqual(float(m.evidence(80, 90, 1, 0)), 4 / 13)
        self.assertLess(risk[2, 1], risk[2, 0])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            m.worlds(100, 100)
        with self.assertRaises(ValueError):
            m.rows(np.array([0, 2]), np.array([0.2, 0.6]))
