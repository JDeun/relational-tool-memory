"""R2416. Check delayed trust, matched choice and the analytic control."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_fit as fit
import torch


class Trust(unittest.TestCase):
    def test_constant(self):
        w = torch.ones(2, dtype=torch.float64)
        for g, d, expected in [
            (-2.0, 1.0, 0.0),
            (2.0, 1.0, 1.0),
            (0.4, 1.0, 0.7),
            (0.0, 0.0, 0.5),
        ]:
            self.assertAlmostEqual(fit.optimum(g * w, d * w, w), expected)

    def test_observation(self):
        x = np.zeros((1, 2, 8, 2, 8))
        grid = np.zeros((1, 2, 4, 4, 4))
        grid[:, :, :, 0, 0] = 0.6
        v, j, _ = fit.data.features(x, grid, np.arange(8)[None], np.array([[0, 1]]))
        self.assertTrue((j == 0).all())
        np.testing.assert_allclose(v[0, :, 3, 1, 2:5], [[0.6, 0, -0.6], [0.6, 1, 0.4]])

    def test_gain(self):
        y = np.ones(64)
        g, d = fit.data.values(1 - y, y, y, np.array(10))
        self.assertEqual(g, 52)
        self.assertEqual(d, 52)
        s = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
        a = (2 * s).sigmoid()
        v = fit.utility(s, g, d)
        actual = 52 * (1 - (1 - a) ** 2)
        torch.testing.assert_close(v, actual)
        torch.testing.assert_close(
            torch.autograd.grad(v, s)[0], torch.autograd.grad(actual, s)[0]
        )


if __name__ == "__main__":
    unittest.main()
