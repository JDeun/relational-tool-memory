"""Independent synthetic checks of the R5645 training law."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_late_prior as m


class LatePrior(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = np.array(list(product(range(33), range(9), range(9))))
        cls.q = np.array([0.2, 0.64])
        cls.joint = m.prior(cls.grid, cls.q)

    def test_paths_and_balanced_class_weights(self):
        self.assertEqual(m.PATHS[:6], tuple((x,) for x in range(35, 46, 2)))
        self.assertEqual(m.PATHS[6:], tuple((x, 80 - x) for x in range(33, 40, 2)))
        self.assertEqual(self.joint.shape, (2673, 10, 2))
        np.testing.assert_allclose(self.joint[:, :6].sum(0), 1 / 24)
        np.testing.assert_allclose(self.joint[:, 6:].sum(0), 1 / 16)
        np.testing.assert_allclose(self.joint.sum((0, 1)), [0.5, 0.5])

    def test_direct_48_position_reference(self):
        for j, path in enumerate(m.PATHS):
            for current in (0, 1):
                kind = current ^ (len(path) % 2)
                segments = []
                for position in range(1, 49):
                    if position in (1, 33, 41):
                        segments.append(np.ones(1))
                    rate = self.q[kind]
                    segments[-1] = np.convolve(segments[-1], [1 - rate, rate])
                    if position in path:
                        kind ^= 1
                a, b, c = segments
                distribution = np.multiply.outer(np.multiply.outer(a, b), c).ravel()
                expected = distribution / (24 if len(path) == 1 else 16)
                np.testing.assert_allclose(
                    self.joint[:, j, current], expected, rtol=1e-12, atol=0
                )

    def test_training_frequencies_and_all_row_targets(self):
        mass = self.joint.sum((1, 2))
        expected = self.joint[:, :, 1].sum(1) / mass
        previous = None
        for seed in range(3):
            freq, target = m.sample(self.joint, seed)
            rng = np.random.default_rng([5645, seed])
            np.testing.assert_array_equal(freq, rng.multinomial(3072, mass))
            self.assertEqual(freq.dtype, np.int64)
            self.assertEqual(freq.shape, (2673,))
            self.assertTrue((freq == 0).any())
            np.testing.assert_allclose(target, expected, rtol=1e-14, atol=0)
            self.assertAlmostEqual(mass @ target, 0.5)
            if previous is not None:
                self.assertFalse(np.array_equal(freq, previous))
            previous = freq

    def test_uninformative_counts_and_orientation(self):
        joint = m.prior(self.grid, [0.35, 0.35])
        _, target = m.sample(joint, 0)
        np.testing.assert_allclose(target, 0.5, rtol=0, atol=1e-14)
        reversed_law = m.prior(self.grid, self.q[::-1])
        np.testing.assert_allclose(
            reversed_law, self.joint[..., ::-1], rtol=1e-12, atol=0
        )

    def test_reject_invalid_grid_rates_seed_and_uncovered_row(self):
        for grid in (self.grid[::-1], self.grid[:-1], self.grid.astype(float)):
            with self.assertRaises(ValueError):
                m.prior(grid, self.q)
        for rates in ([0, 0.2], [0.2, np.nan], [0.2]):
            with self.assertRaises(ValueError):
                m.prior(self.grid, rates)
        for seed in (-1, 3, 1.5, True):
            with self.assertRaises(ValueError):
                m.sample(self.joint, seed)
        bad = self.joint.copy()
        bad[0] += bad[1]
        bad[1] = 0
        for law in (bad, self.joint * 0.5, self.joint[:, :, :1]):
            with self.assertRaises(ValueError):
                m.sample(law, 0)
