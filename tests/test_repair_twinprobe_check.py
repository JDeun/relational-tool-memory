"""Synthetic R7335 checks for peer counts, posterior uncertainty and paired edits."""

import unittest

import numpy as np
from rtm_repair_twinprobe_check import rebuild

SIGNS = [(1, 1), (-1, -1), (-1, 1), (1, -1)]
GRID = [(p, e) for p in (0.25, 0.50, 0.70, 0.95) for e in (0.05, 0.20, 0.35)]


def _peer_posterior():
    """Enumerate the four orientations and errors, then add fifteen peers."""
    likelihood = np.zeros((136, 12))
    for j, (p, e) in enumerate(GRID):
        law = np.zeros(3)
        for h, b, c in np.ndindex(4, 2, 2):
            mismatches = (SIGNS[h][0] != 1 - 2 * b) + (SIGNS[h][1] != 1 - 2 * c)
            prior = p if h == 0 else (1 - p) / 3
            law[mismatches] += prior * (e if b else 1 - e) * (e if c else 1 - e)
        dist = np.ones((1, 1))
        for _ in range(15):
            extended = np.zeros((len(dist) + 1, len(dist) + 1))
            extended[1:, :-1] += law[0] * dist
            extended[:-1, 1:] += law[1] * dist
            extended[:-1, :-1] += law[2] * dist
            dist = extended
        likelihood[:, j] = [dist[a, b] for a in range(16) for b in range(16 - a)]
    np.testing.assert_allclose(likelihood.sum(0), 1, rtol=0, atol=1e-13)
    return likelihood / likelihood.sum(1, keepdims=True)


def _edit(prob, q, start, seen):
    mass = np.zeros(4)
    for weight, (p, e) in zip(prob, GRID, strict=True):
        for h, signs in enumerate(SIGNS):
            term = weight * (p if h == 0 else (1 - p) / 3)
            for j in (0, 1):
                term *= 1 - e if signs[j] == seen[j] else e
            mass[h] += term * (q if signs[0] == signs[1] else 1 - q)
    mass /= mass.sum()
    changed = []
    for j in (0, 1):
        flip = sum(mass[h] for h in range(4) if SIGNS[h][j] < 0)
        changed.append(start[j] * (-1 if flip > 0.5 + 1e-12 else 1))
    return SIGNS.index(tuple(changed))


class TwinProbeCheck(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7335)
        self.q = self.rng.random((8, 4, 16))
        self.signs = self.rng.choice((-1, 1), (8, 4, 2, 2, 16))

    def test_all_histograms_and_decisions(self):
        result = rebuild(self.q, self.signs)
        posterior = _peer_posterior()
        np.testing.assert_allclose(result["posterior"], posterior, atol=1e-13, rtol=0)
        np.testing.assert_allclose(result["mean"], posterior @ GRID, atol=1e-13, rtol=0)
        state = result["state"]
        self.assertEqual(state.shape, (8, 136, 4, 2, 2, 16, 5))
        self.assertTrue(np.isin(state, range(4)).all())
        np.testing.assert_array_equal(
            state[..., 1:], np.broadcast_to(state[:, :1, ..., 1:], state[..., 1:].shape)
        )
        for i, row in enumerate(posterior):
            t, w, b, c, k = i % 8, i % 4, (i // 4) % 2, (i // 8) % 2, (7 * i) % 16
            seen = (self.signs[t, w, 0, b, k], self.signs[t, w, 1, c, k])
            start = SIGNS[w]
            distributions = (row, np.full(12, 1 / 12), np.eye(12)[7])
            expected = [
                _edit(weights, self.q[t, w, k], start, seen)
                for weights in distributions
            ]
            observed = SIGNS.index((start[0] * seen[0], start[1] * seen[1]))
            self.assertEqual(state[t, i, w, b, c, k].tolist(), [*expected, observed, w])

    def test_error_indices_and_no_change(self):
        for w, j, b in np.ndindex(4, 2, 2):
            self.signs[:, w, j, b] = SIGNS[w][j] * (1 - 2 * b)
        state = rebuild(self.q, self.signs)["state"]
        for w, b, c in np.ndindex(4, 2, 2):
            replacement = SIGNS.index((1 - 2 * b, 1 - 2 * c))
            np.testing.assert_array_equal(state[:, :, w, b, c, :, 3], replacement)
            np.testing.assert_array_equal(state[:, :, w, b, c, :, 4], w)

    def test_ties_and_threshold(self):
        # At fixed p=.7, e=.2 with two negative signs, each marginal
        # flip probability is .5 + .018*q / (.032 + .06*q).
        self.signs.fill(-1)
        self.q[:4] = np.array([0, 1e-12, 2e-12, 1])[:, None, None]
        state = rebuild(self.q, self.signs)["state"]
        for w, (x, y) in enumerate(SIGNS):
            np.testing.assert_array_equal(state[0, :, w, ..., :3], w)
            np.testing.assert_array_equal(state[1, :, w, ..., 2], w)
            np.testing.assert_array_equal(
                state[2:4, :, w, ..., 2], SIGNS.index((-x, -y))
            )

    def test_invalid_inputs(self):
        for bad in (np.nan, -0.1, 1.1):
            with self.assertRaises(ValueError):
                rebuild(np.full_like(self.q, bad), self.signs)
        with self.assertRaises(ValueError):
            rebuild(self.q[:7], self.signs)
        with self.assertRaises(ValueError):
            rebuild(self.q, self.signs[:, :, :1])
        self.signs.flat[1] = 0
        with self.assertRaises(ValueError):
            rebuild(self.q, self.signs)
