import unittest
from itertools import product

import numpy as np
from rtm_repair_memodayfocuspair_data import edges
from rtm_repair_memodaygradecap_paths import partition
from rtm_repair_memodaygradecap_score import masses, optimum, table
from rtm_repair_memodaygradecap_verify import check_grid, optimize, signed_mass


class GridAudit(unittest.TestCase):
    def test_strict_crossing_conventions(self):
        base = np.array([-1.0, 1.0, 0.0, 1.0])
        delta = np.array([[[1.0], [-1.0], [1.0], [0.0]]])
        grid = np.array(["0", "1/4", "1/2", "3/4", "1"])
        boundary = np.array([[[3], [2], [1], [5]]])
        self.assertEqual(check_grid(base, delta, boundary, grid), 5)
        boundary[0, 0, 0] = 2
        with self.assertRaises(AssertionError):
            check_grid(base, delta, boundary, grid)

    def test_missing_root(self):
        with self.assertRaises(AssertionError):
            check_grid(
                np.array([1.0]),
                np.array([[[-2.0]]]),
                np.array([[[1]]]),
                ["0", "1/2", "1"],
            )

    def test_signed_mass(self):
        rng = np.random.default_rng(14)
        index = edges(77)
        truth = rng.choice([-1, 1], size=(8, 2, 32))
        tick = rng.integers(9, size=truth.shape)
        np.testing.assert_array_equal(
            signed_mass(index, truth, tick), masses(index, truth, tick)
        )

    def test_optima_and_tie_constraints(self):
        a = np.array([1.0, -1.0, 1.0])
        margin = np.array([0.1, 0.1, -0.2])
        delta = np.array(
            [
                [[-1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]],
                [[0.0, -1.0], [1.0, 0.0], [0.0, 0.0]],
            ]
        )
        mass = np.array([[4, -2], [3, 0], [-7, 1]])
        grid, edge = partition(a, delta)
        size = len(grid)
        pay = table(a, edge, size, mass)
        value, choice = optimum(pay, margin)
        check_grid(a, delta, edge, grid)
        computed = optimize(a, margin, edge, size, mass, choice)
        np.testing.assert_array_equal(computed, value)
        expected = np.zeros(3, dtype=int)
        for i, j, k in product(range(size), repeat=3):
            score = pay[0, i] + pay[1, j] + pay[2, k]
            expected[2] = max(expected[2], score)
            if i == j and i >= k:
                expected[1] = max(expected[1], score)
                if i in (0, size - 1) and k in (0, size - 1):
                    expected[0] = max(expected[0], score)
        np.testing.assert_array_equal(expected, computed)
        choice[1, 1] = (choice[1, 0] + 1) % size
        with self.assertRaises(AssertionError):
            optimize(a, margin, edge, size, mass, choice)
