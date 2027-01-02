import unittest

import numpy as np
from rtm_switch_space import Readout, align, anonymous_pairs, exchanges, replace


class SpaceTest(unittest.TestCase):
    def setUp(self):
        self.h = np.array(
            [[[s // 2, s % 2, k, 0] for s in range(4)] for k in (-1, 1)], float
        )

    def test_projection(self):
        u, checks = align(self.h)
        self.assertAlmostEqual(checks["abs_cosine"], 0)
        np.testing.assert_allclose(np.abs(u), np.eye(4)[:2], atol=1e-9)
        x, y = self.h[0], self.h[1, ::-1]
        np.testing.assert_allclose(replace(x, y, u[0]), x[[2, 3, 0, 1]], atol=1e-9)
        np.testing.assert_allclose(replace(x, y, u[0]), replace(x, y, -u[0]))
        np.testing.assert_allclose(replace(x, x, u[1]), x)
        np.testing.assert_equal(x, self.h[0])

    def test_optimality(self):
        rng = np.random.default_rng(512109901)
        x = rng.normal(size=(6, 4, 11))
        u, _ = align(x)
        for axis in (0, 1):
            d, t = exchanges(x, axis)
            random = rng.normal(size=(150, 11))
            random /= np.linalg.norm(random, axis=1, keepdims=True)
            losses = [np.sum((t - np.outer(d @ q, q)) ** 2) for q in [u[axis], *random]]
            self.assertLessEqual(losses[0], min(losses[1:]))

    def test_pair_discovery(self):
        r = np.random.default_rng(512109902)
        self.assertEqual(anonymous_pairs(self.h, r), [True, True])
        self.assertEqual(anonymous_pairs(self.h[:, [0, 3, 1, 2]], r), [False, False])
        self.assertEqual(anonymous_pairs(self.h * 0, r), [False, False])

    def test_readout(self):
        x = np.eye(4)
        labels = np.stack((np.arange(4), np.arange(3, -1, -1)), axis=1)
        f = Readout(x, labels)
        np.testing.assert_array_equal(f(x), labels)
        np.testing.assert_allclose(
            f.scores(x), Readout(3 * x + 1, labels).scores(3 * x + 1)
        )

    def test_degenerate(self):
        for h in [self.h[:1], self.h * 0]:
            with self.assertRaises(ValueError):
                align(h)
        with self.assertRaises(ValueError):
            Readout(np.zeros((4, 2)), np.zeros((4, 2), int))
