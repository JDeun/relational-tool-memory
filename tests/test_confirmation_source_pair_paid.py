import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_paid as study


class TestPaid(unittest.TestCase):
    def test_forecast(self):
        k = np.linspace(0, 9, 19)
        q = study.forecast(9, k, 0)
        np.testing.assert_allclose(
            q,
            study.old.old.mix(*study.old.old.likelihood(9, k), 0.8),
            rtol=0,
            atol=1e-13,
        )
        for m in study.sweep.EXTRA:
            f = study.forecast(9, k, m)
            np.testing.assert_allclose(f, 1 - f[::-1], rtol=0, atol=1e-13)
            self.assertEqual(f.shape, (19, 9, 5 + m))

    def test_evidence(self):
        y = np.arange(32) % 2
        w = 2 * study.sweep.populations(9, 8)[..., 1].reshape(2, 10, 9, 13)
        s = study.integrate(np.full((11, 10, 32), 0.5), y, w, 8)
        np.testing.assert_allclose(s[..., 0, 3], 0.1356)
        np.testing.assert_allclose(s[..., 1, 3], 0.25)

    def test_bad(self):
        with self.assertRaises(ValueError):
            study.forecast(1, np.array([1.1]), 4)
