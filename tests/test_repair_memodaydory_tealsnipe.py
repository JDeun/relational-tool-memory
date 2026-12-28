import unittest

import numpy as np
import rtm_repair_memodaydory_tealsnipe as a


class Peers(unittest.TestCase):
    def test_leave_out(self):
        par = {
            "center": np.zeros(8),
            "unit": np.ones(8),
            "eps": 0.1,
            "coef": np.zeros((9, 3)),
        }
        ctx = a.c.start(np.eye(35)[0])
        rows = np.zeros((3, 4, 2))
        x = np.ones((3, 35)) / 16
        w, _ = a.weights(ctx, par, x, rows, "external")
        x[0, 0] *= 2
        other, _ = a.weights(ctx, par, x, rows, "external")
        np.testing.assert_allclose(w[0], other[0])
        self.assertGreater(other[1, 1], w[1, 1])

    def test_mixture(self):
        pri = np.array([[0.5, 0.3, 0.2]])
        obs = np.array([[0.1, 0.6, 0.2]])
        np.testing.assert_allclose(
            a.core.norm(pri * obs), np.array([[0.05, 0.18, 0.04]]) / 0.27
        )
