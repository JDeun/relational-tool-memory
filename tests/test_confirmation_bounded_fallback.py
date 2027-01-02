import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_bounded_fallback as m


class TestBoundedFallback(unittest.TestCase):
    def test_crossed(self):
        x = m.project(0.5, 0.2, 0.1, 0.8)
        np.testing.assert_allclose(x, [0.5, 0.2, 0.5, 0.5, 0.2])

    def test_reduce(self):
        x = m.project(0.7, 0.1, 0.4, 0.6)
        np.testing.assert_allclose(x, [0.5, 0.1, 0.5, 0.7, 0.1])

    def test_proposal(self):
        a, z, u, v = np.random.default_rng(5521).uniform(size=(4, 350))
        x = m.project(a, z, u, v)
        np.testing.assert_array_equal(x[:, -1], z)
        self.assertTrue(((x[:, 3] == a) | (x[:, 3] == z)).all())
        for t in np.linspace(0, 1, 11):
            b = t * u + (1 - t) * v
            self.assertTrue(((x[:, 0] - b) ** 2 <= (a - b) ** 2 + 1e-14).all())
        np.testing.assert_array_equal(
            m.project(a, a, u, v), np.repeat(a[:, None], 5, axis=-1)
        )
