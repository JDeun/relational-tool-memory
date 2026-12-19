import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_attenuation as m


class Attenuation(unittest.TestCase):
    def test_exclusion(self):
        z = np.random.default_rng(1).random((4, 2, 2, 2, 2, 3, 12, 2))
        old = m.fold(z, 2)
        z[2] = np.nan
        np.testing.assert_array_equal(m.fold(z, 2), old)
        with self.assertRaises(ValueError):
            m.fold(z, 1)

    def test_solution(self):
        x = np.zeros((12, 2))
        x[0] = 1.0, 0.4
        x[1] = 2.0, -0.1
        a = m.fit(x)
        self.assertAlmostEqual(a[1, 0], 0.45 / 1.05)
        self.assertEqual(a[1, 1], 0)
        np.testing.assert_array_equal(a[1, 2:], 1)
        self.assertEqual(a[2, 0], 0)
        self.assertEqual(a[3, 0], a[3, 1])
        candidate = np.linspace(0, 1, 1001)
        for i, (aa, bb) in enumerate(x):

            def reward(y, aa=aa, bb=bb):
                return 2 * y * bb - y * y * aa - 0.05 * (1 - y) ** 2

            self.assertGreaterEqual(reward(a[1, i]) + 1e-14, reward(candidate).max())

    def test_clock(self):
        p = np.array([0.5, 0.4, 0.6, 0.1])
        q = np.array([[0.52, 0.4, 0.59, 0.4]])
        np.testing.assert_array_equal(
            m.cells(p, q, np.array([0, 3, 7, 8])), [[3, 4, 6, 10]]
        )
        with self.assertRaises(ValueError):
            m.cells(p, q, np.array([-1, 3, 7, 8]))

    def test_against_explicit_loss(self):
        h, b, k = np.array([[0, 128, 0], [0, 1, 2], [5, 6, 7]])
        first = np.array([0.6, 0.4, 0.2])
        q = np.array([[0.1, 0.2, 0.3], [0.9, 0.8, 0.4], [0.2, 0.2, 0.1]])
        mask = {k: np.ones((256, 64), bool) for k in m.score.WINDOWS}
        weights = np.ones((256, 9))
        mass = np.tile([0.7, 0.1, 0.2], (2, 3, 1))
        y = np.ones((256, 64))
        out = m.pool(first, q, np.array([0, 5, 10]), y, mass, weights, (h, b, k), mask)
        a, bb = out[:, 0, 4].sum((0, 1))
        for v in (0, 0.37, 1):
            raw = (first - 1) ** 2 - (first + v * (q - first) - 1) ** 2
            self.assertAlmostEqual((raw * mass[0].T).sum() / 5, 2 * bb * v - a * v * v)
