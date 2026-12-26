"""Tie and exact subset checks on a fully synthetic enumeration."""

import unittest

import numpy as np
import rtm_repair_memodaydory_grid_policy as g
from rtm_repair_memodaydory_grid_bayes import posterior


class Enumerated(unittest.TestCase):
    def test_joint(self):
        y = g.bits(16)
        prob = g.weights(y)[:, 0]
        observed = [(1, 0, False), (2, 1, True), (3, 1, False), (4, 0, False)]
        mask = np.logical_and.reduce(
            [y[:, 2 * x + k] == int(a) for x, k, a in observed]
        )
        for q in (0, 5, 6, 7):
            ix = 2 * y[:, 2 * q] + y[:, 2 * q + 1]
            direct = np.bincount(ix[mask], prob[mask]).reshape(2, 2) / prob[mask].sum()
            np.testing.assert_allclose(
                direct, posterior(observed, q)["joint"], atol=1e-13
            )

    def test_variance(self):
        y = g.bits(8)
        col = np.arange(2, 10)
        p = g.evidence(y, col).mean(axis=1)
        v = g.forecast(y, col, 5, p)
        for i in [0, 25, 76, 183, 240, 255]:
            rows = [
                (int(x) // 2, int(x) % 2, bool(z))
                for x, z in zip(col, y[i], strict=True)
            ]
            self.assertAlmostEqual(
                v[i], posterior(rows, 5)["variance"].sum(), places=12
            )
