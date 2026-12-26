import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_split as m
import rtm_carry_online_budget_confirmation_source_unseen as old


class SplitCounts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = m.grid()

    def test_grid_and_coarse_indices(self):
        self.assertEqual(self.rows.shape, (23409, 4))
        expected = list(product(range(17), range(17), range(9), range(9)))
        np.testing.assert_array_equal(self.rows, expected)
        index = m.coarse(self.rows.astype(np.int8))
        multiplicity = np.r_[1:10, 8:0:-1]
        np.testing.assert_array_equal(index[[0, -1]], [0, 4912])
        np.testing.assert_array_equal(np.bincount(index), np.tile(multiplicity, 289))
        np.testing.assert_array_equal(
            m.coarse([[1, 2, 3, 4], [1, 2, 6, 1]]), [330, 330]
        )

    def test_summing_over_split_recovers_coarse_joint(self):
        rows = np.random.default_rng(44).permutation(self.rows)
        paths = [(), (1,), (16,), (32,), (40,), (1, 47), (31, 41), (42, 46)]
        weights = np.arange(1, 9) / 36
        q = [0.21, 0.64]
        joint = m.distribution(rows, q, paths, weights)
        self.assertEqual(joint.shape, (23409, len(paths), 2))
        merged = np.zeros((4913, len(paths), 2))
        np.add.at(merged, m.coarse(rows), joint)
        original = np.array(list(product(range(17), repeat=3)))
        ref = old.distribution(original, q, paths, weights)
        np.testing.assert_allclose(merged, ref, rtol=1e-13, atol=0)

    def test_boundaries_in_and_around_last_two_segments(self):
        q = [0.17, 0.78]
        paths = [(), (39,), (40,), (41,), (47,), (33, 39), (39, 41), (41, 47)]
        weights = np.full(len(paths), 1 / len(paths))
        joint = m.distribution(self.rows, q, paths, weights)
        for j, path in enumerate(paths):
            for current in (0, 1):
                # Roll forward, flipping immediately after each specified sample.
                state = current ^ (len(path) % 2)
                rates = []
                for pos in range(1, 49):
                    rates.append(q[state])
                    if pos in path:
                        state ^= 1
                prob = joint[:, j, current] / (weights[j] / 2)
                for col, segment in enumerate(np.split(rates, [16, 32, 40])):
                    pmf = np.ones(1)
                    for rate in segment:
                        pmf = np.convolve(pmf, [1 - rate, rate])
                    marginal = np.bincount(self.rows[:, col], weights=prob)
                    np.testing.assert_allclose(marginal, pmf, rtol=1e-12, atol=0)

    def test_invalid_inputs(self):
        for bad in (
            self.rows[:, :3],
            self.rows.astype(float),
            [[0, 1, -1, 5]],
            [[0, 1, 2, 9]],
        ):
            with self.assertRaises(ValueError):
                m.coarse(bad)
        for bad in (self.rows[:-1], np.zeros_like(self.rows)):
            with self.assertRaises(ValueError):
                m.distribution(bad, [0.2, 0.8], [()], [1])
        for q in ([0, 0.9], [0.1, 1], [0.5], [0.4, np.nan]):
            with self.assertRaises(ValueError):
                m.distribution(self.rows, q, [()], [1])
        for path in ((0,), (48,), (3, 4, 5), (40, 40), (42, 39), (True,), (40.5,)):
            with self.assertRaises(ValueError):
                m.distribution(self.rows, [0.2, 0.8], [path], [1])
        for paths, weights in (
            ([(), ()], [0.5, 0.5]),
            ([(), (15,)], [1.1, -0.1]),
            ([()], [0.9]),
            ([()], [1, 0]),
        ):
            with self.assertRaises(ValueError):
                m.distribution(self.rows, [0.2, 0.8], paths, weights)


if __name__ == "__main__":
    unittest.main()
