"""Synthetic dual checks against exact finite candidate sets."""

import unittest

import numpy as np
from rtm_repair_memotimemix_dual import dual


def _vertices(worlds):
    """The envelope minimum is attained at an endpoint or a line crossing."""
    first, second = worlds.astype(np.longdouble)
    i, j = np.triu_indices(28, 1)
    start = second[i] - second[j]
    end = first[i] - first[j]
    crossing = start * end < 0
    t = start[crossing] / (start[crossing] - end[crossing])
    points = np.r_[0, t, 1][:, None]
    return (points * first + (1 - points) * second).max(axis=1).min()


class TimeMixDualTest(unittest.TestCase):
    def test_exact_worlds_flat_and_boundary_optima(self):
        reward = np.zeros((6, 2, 28))
        reward[0, :, :2] = [[1, 0], [0, 1]]
        reward[1, :, :3] = [[1, 0, 0.6], [0, 1, 0.6]]
        reward[2, :, :2] = [[1, 0], [0, 1 / 3]]
        reward[3, :, 0] = [0.9, 0.2]
        reward[4, :, 0] = [0.3, 1]
        result = dual(reward)
        self.assertEqual(result.shape, (6,))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(
            result, [0.5, 0.6, 0.25, 0.2, 0.3, 0.0], atol=1e-13, rtol=0
        )

    def test_robust_rule_pair_mixture_beats_any_single_pair(self):
        # Two possible rule distributions. The common rule plus one of
        # two alternatives covers 60% in the worse world, mixing reaches 80%.
        probs = np.zeros((2, 8))
        probs[:, :3] = [[0.6, 0.4, 0], [0.6, 0, 0.4]]
        i, j = np.triu_indices(8, 1)
        reward = probs[:, i] + probs[:, j]
        self.assertEqual(reward.min(axis=0).max(), 0.6)
        self.assertAlmostEqual(dual(reward[None])[0], 0.8, places=13)

    def test_random_vertices_degenerate_slopes_and_permutations(self):
        rng = np.random.default_rng(832901)
        reward = rng.random((128, 2, 28))
        reward[:16] = np.round(reward[:16], 1)
        reward[16:32] = 0.5 + 1e-10 * reward[16:32]
        reward[32:48, :, 1::2] = reward[32:48, :, ::2]
        expected = np.array([_vertices(pair) for pair in reward])
        original = reward.copy()
        np.testing.assert_allclose(dual(reward), expected, rtol=0, atol=1e-13)
        np.testing.assert_array_equal(reward, original)
        swapped = reward[:, ::-1, rng.permutation(28)]
        np.testing.assert_allclose(dual(swapped), expected, rtol=0, atol=1e-13)

    def test_invalid_rewards(self):
        valid = np.zeros((3, 2, 28))
        for bad in (
            valid[:, 0],
            valid[:, :, :-1],
            valid.astype(np.float32),
            valid + np.nan,
            valid - 0.1,
            valid + 1.001,
        ):
            with self.assertRaises(ValueError):
                dual(bad)
