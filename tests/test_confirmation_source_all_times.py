import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_all_times as m
import rtm_carry_online_budget_confirmation_source_split as split


class AllChangeTimes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = np.array(list(product(range(33), range(9), range(9))), dtype=np.int8)

    def test_group_prior_and_colliding_signatures(self):
        prior = m._prior()
        self.assertEqual(prior.shape, (33, 9, 9))
        self.assertFalse(prior.flags.writeable)
        self.assertAlmostEqual(prior[0, 0, 0], 1 / 3)
        self.assertAlmostEqual(prior[32, 8, 7], 1 / (3 * 47))
        self.assertAlmostEqual(prior[0, 0, 1], 7 / (3 * 1081))
        # Boundary 1 or any of 31 adjacent pairs entirely within the first 32.
        self.assertAlmostEqual(prior[1, 0, 0], 1 / (3 * 47) + 31 / (3 * 1081))
        self.assertEqual(prior[:, :, 8].sum(), 0)

    def test_subset_matches_split_after_coarsening(self):
        rows = split.grid()
        q = np.array([0.24, 0.61])
        paths = [(), (1,), (32,), (40,), (47,), (9, 10), (17, 41), (32, 40), (40, 47)]
        weights = np.arange(1, len(paths) + 1, dtype=float)
        weights /= weights.sum()
        mass = np.zeros(m.SHAPE)
        for path, weight in zip(paths, weights, strict=True):
            mass[m._signature(path)] += weight
        conditional = m._conditional(mass, q)
        merged = np.ravel_multi_index(
            (rows[:, 0] + rows[:, 1], rows[:, 2], rows[:, 3]), m.SHAPE
        )
        expected = np.zeros((2673, 2))
        joint = split.distribution(rows, q, paths, weights)
        np.add.at(expected, merged, 2 * joint.sum(1))
        np.testing.assert_allclose(conditional, expected, rtol=1e-12, atol=0)

    def test_identical_and_swapped_reply_laws(self):
        p = m.posterior(self.grid, [0.13, 0.47])
        self.assertEqual(p.shape, (2673,))
        self.assertEqual(p.dtype, np.float64)
        self.assertTrue(((0 <= p) & (p <= 1)).all())
        self.assertLess(p[0], 0.5)
        self.assertGreater(p[-1], 0.5)
        np.testing.assert_allclose(
            m.posterior(self.grid, [0.47, 0.13]), 1 - p, atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(
            m.posterior(self.grid, [0.32, 0.32]), 0.5, atol=1e-14, rtol=0
        )

    def test_reject_wrong_grid_or_rates(self):
        for grid in (
            self.grid[:-1],
            self.grid[::-1],
            self.grid.astype(float),
            np.zeros_like(self.grid),
        ):
            with self.assertRaises(ValueError):
                m.posterior(grid, [0.1, 0.5])
        for q in ([0.1], [np.nan, 0.8], [0, 0.4], [0.2, 1]):
            with self.assertRaises(ValueError):
                m.posterior(self.grid, q)


if __name__ == "__main__":
    unittest.main()
