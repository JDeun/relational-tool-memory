"""R2794. Check gate equality, timing, and the exact bound on the change."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_reversion_fit as fit
import torch


class Reversion(unittest.TestCase):
    def test_disabled(self):
        g = torch.Generator().manual_seed(279401)

        def draw(*shape):
            return torch.randn(*shape, dtype=torch.float64, generator=g)

        x = draw(3, 4, 64, 20)
        common = draw(20)
        raw = draw(3, 4, 4)
        t = draw(4, 20)
        expected = (x @ common).sigmoid()
        for signal, theta in ((raw * 0, t), (raw, t * 0)):
            torch.testing.assert_close(fit.strength(signal, theta, common, x), expected)

    def test_change_confined_to_return_mass(self):
        f = np.array([0.5, 0.45, 0.7])
        b = np.array([0.4, 0.45, 0.6])
        stats = np.array(
            [
                [[0.4, 0.1, 0.5, 0.3], [0, 0, 0, 0]],
                np.zeros((2, 4)),
                [[0, 0, 0, 0], [0.3, 0.1, 0.4, 0.2]],
            ]
        )
        pred, x, d = fit.features(np.ones((3, 8)), b, f, stats, stats.sum(-2))
        np.testing.assert_allclose(d, [-0.175, 0, 0])
        self.assertEqual(x.shape, (3, 20))
        for a in np.linspace(0, 1, 101):
            p = f + a * d
            self.assertTrue((abs(p - f) <= stats[:, 0, 2]).all())
            np.testing.assert_allclose(p, (1 - a) * f + a * pred["return"])

    def test_no_future_effect(self):
        b = np.full(8, 0.45)
        stats = np.zeros((8, 2, 4))

        def features(k):
            f = b.copy()
            f[5:] = k
            return fit.features(np.ones((8, 8)), b, f, stats, stats.sum(-2))[1]

        np.testing.assert_array_equal(features(0.9)[:5], features(0.1)[:5])


if __name__ == "__main__":
    unittest.main()
