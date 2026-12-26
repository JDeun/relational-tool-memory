import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_temporal_timing as t


class Timing(unittest.TestCase):
    def test_unobserved_flip(self):
        steps = np.array([[0, 1, 2, 3, 4, 5, 9, 12]])
        flips = np.array([[0, 64, 128, 32]])
        k = np.repeat([7, 8, 9, 10, 12], 4)
        m, (one, two, many) = t.partitions(
            steps, flips, np.zeros_like(k), np.tile(np.arange(4), 5), k
        )
        np.testing.assert_array_equal(
            np.stack(m)[:, ::4],
            [[0, 0, 0, 1, 1], [0, 0, 1, 1, 1], [0, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
        )
        self.assertEqual(len(np.unique(one)), 2)
        self.assertEqual(two[8], two[10])
        self.assertNotEqual(two[8], two[9])
        self.assertEqual(two[16], two[18])
        self.assertNotEqual(many[16], many[18])
        self.assertTrue(np.all(one == np.tile(one[:4], 5)))

    def test_grouped_optimum_and_weighting(self):
        a = np.array([[0.0, 0.0, 0.1, 0.6]])
        p = np.array([1.0, 1.0, 0.1, 0.8])
        y = np.array([0.0, 1.0, 0.0, 0.0])
        w = np.array([[1.0, 3.0, 2.0, 2.0]])
        ids = np.array([0, 0, 1, 2])
        np.testing.assert_allclose(t.grouped(a, p, y, w, ids), [[0.75, 0.75, 0.1, 0.6]])
        np.testing.assert_allclose(t.grouped(a, p, y, w, ids, True), [[1, 1, 0.1, 0.6]])
        np.testing.assert_array_equal(t.grouped(a, p, y, 0 * w, ids), a)

    def test_optimum_against_grid(self):
        rng = np.random.default_rng(5587)
        a = rng.random((3, 40))
        p = rng.random(40)
        w = rng.random((3, 40))
        y = rng.integers(2, size=40)
        ids = np.arange(40) % 5
        best = t.grouped(a, p, y, w, ids)
        for _ in range(100):
            cand = a + (p - a) * rng.random((3, 5))[:, ids]
            self.assertTrue(
                (w * (best - y) ** 2).sum() <= (w * (cand - y) ** 2).sum() + 1e-12
            )

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            t.best_rate(np.zeros(1), np.ones(1))
        with self.assertRaises(ValueError):
            t.partitions(
                np.arange(8)[None], np.zeros((1, 1), int), *[np.zeros(1, int)] * 3
            )
