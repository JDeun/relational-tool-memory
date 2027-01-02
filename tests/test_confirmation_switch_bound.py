import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_switch_bound as m


class SwitchBoundTest(unittest.TestCase):
    def test_weighted(self):
        a = np.array([0.0, 0.0, 0.7, 0.3])
        b = np.array([1.0, 1.0, 0.2, 0.3])
        y = np.array([0.0, 1.0, 0.0, 1.0])
        w = np.array([1.0, 3.0, 1.0, 1.0])
        key = np.array([3, 3, 9, 2])
        np.testing.assert_allclose(m.best_mix(a, b, y, w, key), [0.75, 0.75, 0.2, 0.3])
        with self.assertRaises(ValueError):
            m.best_mix(a, b, y, -w, key)

    def test_rewrite(self):
        y = np.array([1.0, 1.0, 0.0, 1.0])
        a = np.zeros((1, 4))
        w = np.array([[[1.0, 1.0, 1.0, 1.0]], [[1.0, 1.0, 3.0, 1.0]]])
        out = m.grouped(a, 1 - a, y, w, np.zeros(4, int), np.array([0, 0, 1, 1]))
        np.testing.assert_allclose(out[:, 0, :, 0], [[0.75] * 4, [0.5] * 4])
        np.testing.assert_allclose(
            out[:, 0, :, 1], [[1, 1, 0.5, 0.5], [1, 1, 0.25, 0.25]]
        )
        np.testing.assert_allclose(out[:, 0, :, 2], [y, y])

    def test_hull(self):
        y = np.array([1.0, 0.0])
        c = np.array([[0.4, 0.6]])
        p = np.array([0.9, 0.1])
        x = np.array([[[a, 1 - a]] for a in (0.7, 0.6, 0.5, 0.45, 0.42, 0.41, 0.4)])
        out = m.pointwise(x, c, p, np.array([0.55, 0.45]), np.array([0.6, 0.4]), y)
        np.testing.assert_allclose(out[:, 0, 0], [0.41, 0.7, 0.6, 0.7, 0.7, 0.9, 0.7])
        with self.assertRaises(ValueError):
            m.pointwise(x, c, p, c, c, y)

    def test_safe(self):
        g = np.random.default_rng(5519)
        y = g.integers(0, 2, 90)
        p, c, u, v = g.random((4, 3, 90))
        arms = m.project_revision(c, g.random((7, 3, 90)), u, v)
        out = m.pointwise(arms, c, p, u, v, y)
        np.testing.assert_allclose((out[3] - y) ** 2, ((arms - y) ** 2).min(0))
        for mean in [u, v]:
            self.assertLessEqual(np.max((out[6] - mean) ** 2 - (c - mean) ** 2), 1e-12)
