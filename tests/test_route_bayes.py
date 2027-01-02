"""Independent dense transition checks for hidden delivery links."""

import unittest

import numpy as np
from route_bayes import fit, posterior


def transition(q):
    # Independent oracle over all 64 x 64 possible transitions.
    matrix = np.zeros((64, 64))
    for i in range(64):
        for j in range(64):
            distance = sum(a != b for a, b in zip(f"{i:06b}", f"{j:06b}", strict=True))
            if distance == 0:
                matrix[i, j] = 1 - q
            elif distance == 1:
                matrix[i, j] = q / 6
    return matrix


def dense_posterior(old, recent, params):
    joint = np.zeros((len(old), 64))
    for weight, rate, change in params:
        past = np.where(old, 1 - rate, rate).prod(1) / 64
        now = np.where(recent, 1 - rate, rate).prod(1)
        joint += weight * (past @ transition(change)) * now
    return joint / joint.sum(1, keepdims=True)


def dense_em(old, recent, truth, params):
    # Enumerate all 64 past states even when their transition probability is 0.
    observed = recent[np.arange(len(truth)), :, truth]
    same = np.arange(64)[None, :] == truth[:, None]
    errors = np.count_nonzero(old == 0, axis=1)
    errors += np.count_nonzero(observed == 0, axis=1, keepdims=True)
    basis = transition(1.0)[:, truth].T
    for _ in range(24):
        raw = []
        for weight, rate, change in params:
            old_p = np.prod(np.where(old, 1 - rate, rate), axis=1)
            new_p = np.prod(np.where(observed, 1 - rate, rate), axis=1, keepdims=True)
            p = change * basis + (1 - change) * same
            raw.append(weight * p * old_p * new_p)
        w = np.array(raw)
        w /= w.sum((0, 2), keepdims=True)
        for k, joint in enumerate(w):
            count = joint.sum()
            params[k] = [
                (count + 1) / (len(truth) + len(params)),
                ((joint * errors).sum() + 1) / (16 * count + 2),
                (joint[~same].sum() + 1) / (count + 2),
            ]
    return np.array(params)


class DirectFilter(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(484801001)
        self.old = rng.integers(0, 2, size=(9, 12, 64), dtype=np.uint8)
        self.now = rng.integers(0, 2, size=(9, 4, 64), dtype=np.uint8)
        self.truth = rng.integers(0, 64, size=9)
        self.mixed = [[0.3, 0.05, 0.4], [0.7, 0.27, 0.8]]

    def test_dense_oracle_including_constant_rows(self):
        self.old[0] = 1
        self.old[1, 6:] = 1 - self.old[1, :6]
        for params in (self.mixed, [[1, 0.05, 0]], [[1, 0.35, 1]]):
            out = posterior(self.old, self.now, params)
            expected = dense_posterior(self.old, self.now, params)
            self.assertEqual(out.dtype, np.float64)
            np.testing.assert_allclose(out, expected, atol=1e-14, rtol=1e-13)

    def test_exact_bit_recovery_and_one_flip(self):
        state = 13
        old = np.zeros((1, 12, 64), dtype=bool)
        old[:, :, state] = True
        new = np.ones((1, 4, 64), dtype=bool)
        result = posterior(old, new, [[1, 0, 0.6]])[0]
        expected = np.zeros(64)
        expected[state] = 0.4
        expected[[12, 15, 9, 5, 29, 45]] = 0.1
        np.testing.assert_allclose(result, expected)

    def test_em_against_dense_marginalization(self):
        for init in ([[1, 0.16, 0.5]], [[0.5, 0.04, 0.25], [0.5, 0.28, 0.75]]):
            actual = fit(self.old, self.now, self.truth, mixed=len(init) == 2)
            expected = dense_em(self.old, self.now, self.truth, init)
            self.assertEqual(actual.dtype, np.float64)
            np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=1e-13)

    def test_link_relabelling_and_log_order(self):
        idx = np.array([int(f"{j:06b}"[::-1], 2) for j in range(64)])
        old = self.old[:, ::-1, idx]
        new = self.now[:, ::-1, idx]
        original = posterior(self.old, self.now, self.mixed)
        np.testing.assert_allclose(posterior(old, new, self.mixed), original[:, idx])
        np.testing.assert_allclose(
            fit(old, new, idx[self.truth]), fit(self.old, self.now, self.truth)
        )

    def test_invalid_data(self):
        self.assertRaises(ValueError, posterior, self.old, self.now, [[0.1, 0.1, 0.5]])
        self.assertRaises(ValueError, fit, self.old, self.now, self.truth - 64)
        self.assertRaises(ValueError, posterior, self.old[:, 1:], self.now, self.mixed)
        self.assertRaises(ValueError, posterior, self.old, self.now * 2, self.mixed)
        self.assertRaises(ValueError, posterior, self.old * 0, self.now, [[1, 0, 0.5]])
