"""R5638 synthetic finite-pool checks, independent of study files."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_strata as m


class FiniteStrata(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = np.array(list(product(range(17), repeat=3)), dtype=np.uint8)

    def setUp(self):
        self.joint = np.zeros((4913, 3, 2))
        self.rows = np.array([3, 4, 2, 5, 1, 7, 11, 15])
        self.high = (np.arange(len(self.rows)) % 5) / 4
        self.joint[self.rows, 0, 0] = (1 - self.high) / 8
        self.joint[self.rows, 1, 1] = self.high / 8
        self.q = np.array([0.125, 0.625])

    def test_exact_rng_order_and_shared_potential_bits(self):
        size = 128
        rng = np.random.default_rng([5638, 0, size, 7])
        mass = np.zeros(4913)
        mass[self.rows] = 1 / 8
        counts = rng.multinomial(4 * size, mass)
        deviation = abs(self.grid[:, 2].astype(int) - 3)
        ranked = np.sort(np.repeat(deviation, counts))
        median = ranked[2 * size - 1]
        tie = np.flatnonzero(deviation == median)
        low = counts.copy()
        low[deviation >= median] = 0
        leftover = 2 * size - low.sum()
        self.assertTrue(0 < leftover < counts[tie].sum())
        low[tie] = rng.multivariate_hypergeometric(
            counts[tie], leftover, method="marginals"
        )
        strata = np.array([low, counts - low])
        rates = np.zeros_like(mass)
        rates[self.rows] = 0.125 + 0.5 * self.high
        ones = rng.binomial(strata, rates, size=strata.shape)
        pool = np.stack((strata - ones, ones), axis=2)

        def take(x, n):
            return rng.multivariate_hypergeometric(
                x.flatten(), n, method="marginals"
            ).reshape(x.shape)

        expected = np.array(
            [
                [take(pool[0], 32), take(pool[1], 96)],
                [take(pool[0], 96), take(pool[1], 32)],
                take(pool, 128),
            ]
        )
        with np.errstate(divide="raise", invalid="raise"):
            result, selected = m.sample(self.joint, self.q, self.grid, 0, size, 7)
        np.testing.assert_array_equal(result, strata)
        np.testing.assert_array_equal(selected, expected)
        self.assertTrue((selected <= pool).all())

    def test_budgets_ordering_and_types(self):
        for size in (128, 2048, 32768):
            strata, chosen = m.sample(self.joint, self.q, self.grid, 0, size, 63)
            self.assertEqual(strata.dtype, np.int64)
            self.assertEqual(chosen.dtype, np.int64)
            self.assertEqual(strata.shape, (2, 4913))
            self.assertEqual(chosen.shape, (3, 2, 4913, 2))
            np.testing.assert_array_equal(strata.sum(1), 2 * size)
            np.testing.assert_array_equal(chosen.sum((1, 2, 3)), size)
            np.testing.assert_array_equal(
                chosen[:2].sum((2, 3)), size // 4 * np.array([[1, 3], [3, 1]])
            )
            self.assertTrue((chosen.max(0).sum(-1) <= strata).all())
            distance = np.abs(self.grid[:, 2].astype(int) - 3)
            self.assertLessEqual(
                distance[strata[0] > 0].max(), distance[strata[1] > 0].min()
            )

    def test_all_tied_rows_and_deterministic_bits(self):
        joint = np.zeros((4913, 5, 2))
        rows = np.arange(16) * 17 + 3
        labels = np.arange(16) % 2
        joint[rows, 4, labels] = 1 / 16
        strata, chosen = m.sample(joint, [0, 1], self.grid, 1, 2048, 0)
        self.assertTrue((strata[:, rows] > 0).all())
        np.testing.assert_array_equal(strata[:, rows].sum(1), 4096)
        np.testing.assert_array_equal(chosen[:, :, rows, 1 - labels], 0)
        np.testing.assert_array_equal(chosen[:, :, rows, labels].sum((1, 2)), 2048)

    def test_invalid_requests(self):
        for env, size, repeat in ((-1, 128, 0), (0, 32, 0), (0, 128, -1)):
            with self.assertRaises(ValueError):
                m.sample(self.joint, self.q, self.grid, env, size, repeat)
        for joint, q, grid in (
            (self.joint * 2, self.q, self.grid),
            (self.joint.transpose(0, 2, 1), self.q, self.grid),
            (self.joint, self.q, self.grid[::-1]),
            (self.joint, self.q, self.grid[:, :2]),
            (self.joint, [0.2, np.nan], self.grid),
        ):
            with self.assertRaises(ValueError):
                m.sample(joint, q, grid, 0, 128, 0)
