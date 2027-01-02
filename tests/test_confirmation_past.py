import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_past as m


class PastTest(unittest.TestCase):
    def test_no_lookahead(self):
        a = np.arange(8 * 3 * 6).reshape(8, 3, 6) / 30
        b = a.copy()
        b[..., 2:] = -4
        x = m.past(a)
        np.testing.assert_array_equal(x[..., :4], m.past(b)[..., :4])
        self.assertFalse(np.array_equal(x[0, ..., 4:], m.past(b)[0, ..., 4:]))
        np.testing.assert_array_equal(x[..., ::2], x[..., 1::2])
        np.testing.assert_allclose(x[0, ..., 0], 0.5)
        np.testing.assert_array_equal(x[7, 0], x[0, 3])
        np.testing.assert_array_equal(x[7, 4], x[0, 7])
        with self.assertRaises(ValueError):
            m.past(a[..., :5])

    def test_exact(self):
        rng = np.random.default_rng(5498)
        shape = (8, 4, 6)
        w = rng.choice([0.0, 0.5, 1.0], shape)
        rates = m.past(rng.normal(size=shape))
        h = np.zeros(shape, dtype=int)
        reference, a, b = m.compress(w, h, h, rates)
        p, y, q, r = 0.6, 1.0, 0.4, 0.85
        c = m.coefficients(p, y, q, r)
        total = reference[0, 0] * c[0] + a[:, 0, 0] * c[1] + b[:, 0, 0] * c[2]
        prob = q + (r - q) * rates
        gains = (w * ((p - y) ** 2 - (prob - y) ** 2)).sum((1, 2, 3)) / 4
        np.testing.assert_allclose(
            total, np.r_[gains[:7], gains[7:].mean()], atol=1e-12
        )
        self.assertGreater(b[0, 0, 0] * reference[0, 0], a[0, 0, 0] ** 2)
