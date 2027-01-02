import unittest
from fractions import Fraction
from itertools import product

import numpy as np
from rtm_repair_memodaygradecap_paths import partition
from rtm_repair_memodaygradecap_score import optimum, table


class Path(unittest.TestCase):
    def test_roots_zero_and_ulp(self):
        base = np.array([-1.0, 0.0, 1.0])
        delta = np.array(
            [
                [[1.0, 0.0], [1.0, -1.0], [-1.0, 0.0]],
                [[np.nextafter(1.0, 2.0), 0.0], [0.0, 1.0], [0.0, -1.0]],
            ]
        )
        mass = np.array([[4, -1], [0, 4], [-1, -4]])
        grid, jump = partition(base, delta)
        scores = table(base, jump, len(grid), mass)
        for j, k in np.ndindex(scores.shape):
            p = Fraction(grid[k])
            truth = 0
            for arm, t in np.ndindex(2, 2):
                d = delta[arm, j, t] or base[j]
                yes = (1 - p) * Fraction(base[j]) + p * Fraction(d) > 0
                truth += (1 - 2 * arm) * mass[j, t] * yes
            self.assertEqual(truth, scores[j, k])

    def test_exhaustive_with_tied_margins(self):
        rng = np.random.default_rng(9534)
        margins = np.array([3, 1, 1, 0])
        for _ in range(8):
            scores = rng.integers(-8, 9, size=(4, 5))
            value, _ = optimum(scores, margins)
            bounds = [-100] * 3
            for q in product(range(5), repeat=4):
                index = list(q)
                gain = scores[np.arange(4), index].sum()
                bounds[2] = max(bounds[2], gain)
                if q[0] >= q[1] == q[2] >= q[3]:
                    bounds[1] = max(bounds[1], gain)
                    if set(q) <= {0, 4}:
                        bounds[0] = max(bounds[0], gain)
            np.testing.assert_array_equal(value, bounds)
