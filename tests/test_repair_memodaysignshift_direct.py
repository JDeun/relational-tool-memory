"""Check R9042 against direct events, forward transition and analytic edge cases."""

import unittest

import numpy as np
from rtm_repair_memodaysignshift_direct import fit, graphs, posterior, transition


def _evidence(events):
    total = np.zeros((8, 8), dtype=np.int64)
    count = np.zeros_like(total)
    for i, j, y in events:
        total[i, j] += y
        count[i, j] += 1
    return total + total.T, count + count.T


def _probabilities(g, events, k):
    p = np.ones(len(g))
    for i, j, y in events:
        p *= (1 + y * k * g[:, i, j]) / 2
    return p / p.sum()


class SignShiftDirectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = graphs()
        cls.idx = transition(cls.g)
        cls.empty = _evidence([])

    def test_complete_signed_partitions(self):
        g = self.g
        self.assertEqual(g.shape, (2240, 8, 8))
        self.assertEqual(np.unique(g.reshape(len(g), -1), axis=0).shape[0], 2240)
        np.testing.assert_array_equal(np.diagonal(g, axis1=1, axis2=2), 1)
        np.testing.assert_array_equal(g, g.swapaxes(1, 2))
        np.testing.assert_array_equal(np.abs(g).sum(axis=2), 4)
        np.testing.assert_array_equal(g @ g, 4 * g)
        sectors, counts = np.unique(np.abs(g[:, 0]), axis=0, return_counts=True)
        self.assertEqual(len(sectors), 35)
        np.testing.assert_array_equal(counts, 64)

    def test_transitions_preserve_graph_order(self):
        order = np.random.default_rng(1).permutation(len(self.g))
        g = self.g[order]
        indices = transition(g)
        self.assertEqual(indices.shape, (len(g), 16))
        self.assertTrue(np.all(np.diff(np.sort(indices, axis=1), axis=1) > 0))
        for column in indices.T:
            np.testing.assert_array_equal(column[column], np.arange(len(g)))
            np.testing.assert_array_equal(np.abs(g[column]), np.abs(g))
            # One flipped vertex in each clique of four changes its three
            # incident edge signs and exactly one incidence at each peer.
            degree = (g[column] != g).sum(-1)
            np.testing.assert_array_equal((degree == 3).sum(1), 2)
            np.testing.assert_array_equal(((degree == 3) & (g[:, 0] != 0)).sum(1), 1)
            np.testing.assert_array_equal((degree == 1).sum(1), 6)

    def test_no_signal_and_conflicting_evidence(self):
        g = self.g
        conflict = _evidence([(0, 1, 1), (0, 1, -1)])
        p0 = fit(g, conflict, 0.0)
        np.testing.assert_array_equal(p0, 1 / len(g))
        prior, updated = posterior(g, self.idx, self.empty, conflict, 0.8, 0.6)
        np.testing.assert_array_equal(prior, p0)
        within = g[:, 0, 1] != 0
        self.assertAlmostEqual(updated[within][0] / updated[~within][0], 1 - 0.6**2)
        self.assertAlmostEqual(updated.sum(), 1.0)

    def test_one_sided_response(self):
        k = 0.69
        one = _evidence([(3, 5, -1)])
        p = fit(self.g, one, k)
        np.testing.assert_allclose(p, (1 - k * self.g[:, 3, 5]) / 2240, rtol=1e-14)
        self.assertAlmostEqual(p @ self.g[:, 3, 5], -k * 3 / 7)

    def test_full_bayes_by_forward_mass(self):
        g = self.g
        old = [(0, 4, 1), (6, 3, -1), (0, 4, -1), (7, 2, 1), (2, 1, 1), (3, 0, -1)]
        new = [(5, 2, -1), (4, 6, 1), (6, 4, 1), (7, 3, -1)]
        p = _probabilities(g, old, 0.58)
        q = _probabilities(g, new, 0.34)
        prior = p / 2
        np.add.at(prior, self.idx, p[:, None] / 32)
        updated = prior * q
        updated /= updated.sum()
        args = (_evidence(old), _evidence(new))
        actual = posterior(g, self.idx, *args, 0.58, 0.34)
        np.testing.assert_allclose(actual[0], prior, rtol=1e-14)
        np.testing.assert_allclose(actual[1], updated, rtol=1e-14)

    def test_large_counts_preserve_recoverable_tail(self):
        # Strong evidence for the same partition, then reject all within-
        # partition correlations. Even the previously tiny cross-sector
        # mass must be able to win.
        a, n = _evidence([(0, 1, 1)])
        old = (100000 * a, 100000 * n)
        new = (0 * a, 1000000 * n)
        prior, updated = posterior(self.g, self.idx, old, new, 0.8, 0.8)
        across = self.g[:, 0, 1] == 0
        self.assertAlmostEqual(prior[across].sum(), 0.0)
        self.assertAlmostEqual(updated[across].sum(), 1.0)

    def test_invalid_inputs(self):
        x, n = _evidence([(2, 1, -1)])
        for bad, k in (
            ((x, n), 1),
            ((x, n), -0.5),
            ((x, 2 * n), 0.5),
            ((3 * x, n), 0.5),
            ((x + np.eye(8), n), 0.5),
            ((np.triu(x), n), 0.5),
        ):
            with self.assertRaises(ValueError):
                fit(self.g, bad, k)
        with self.assertRaises(ValueError):
            transition(np.zeros_like(self.g))
