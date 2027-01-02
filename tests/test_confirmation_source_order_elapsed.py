import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_elapsed as m


class TestElapsed(unittest.TestCase):
    def test_pairing(self):
        _, d, e = m.sample(720, 50)
        np.testing.assert_array_equal(d[0] < 1, e[0] < 0.1)
        np.testing.assert_array_equal(d[1] < 1, e[0] > 0.1)
        np.testing.assert_array_equal(e[1] < 0.1, d[0] > 1)

    def test_path(self):
        _, d, e = m.sample(980, 12)
        for k in (0.1, 0.14, 0.0, 1):
            a, b = m.forward(d[1, :, None], e[0, :, None], m.BITS, k)
            c, v = m.audit(d[1], e[0], k)
            np.testing.assert_allclose(a, c, atol=1e-14, rtol=0)
            np.testing.assert_allclose(b, v, atol=1e-14, rtol=0)

    def test_conditional_regret(self):
        p = np.array([0, 0.2, 0.5, 1.0])
        _, low = m.policy(p, p)
        np.testing.assert_allclose(
            low, [0.25, 0.25, 0.25 - (0.25 - 0.11) / 9, 0.25 - 0.89 / 9]
        )
        for u in m.GRID:
            _, actual = m.policy(p, u)
            self.assertTrue((actual >= low - 1e-12).all())

    def test_masks(self):
        _, d, e = m.sample(4, 16)
        a = m.calculate(d[0], e[0], [0.2, 0.21, 0.22], np.linspace(0.1, 0.9, 8))
        b = m.calculate(d[1], e[0], [0.2, 0.21, 0.22], np.linspace(0.1, 0.9, 8))
        c = m.calculate(d[0], e[1], [0.2, 0.21, 0.22], np.linspace(0.1, 0.9, 8))
        np.testing.assert_array_equal(m.contrasts(a, b)[:, [2, 3]], 0)
        np.testing.assert_array_equal(m.contrasts(a, c)[:, [1, 3]], 0)
        np.testing.assert_array_equal(m.contrasts(a, a), 0)
