"""Synthetic sequential checks with an explicit twelve-state transition matrix."""

import unittest
from math import exp, log

import numpy as np
from rtm_trace_recheck_reference import weights


def oracle(keys, counts, theta, wrong_power=False):
    stay, flip, move, sleep, wake, beta = theta
    matrix = np.zeros((2, 12, 12))
    for i in range(6):
        matrix[:, i, :6] = move / 4
        matrix[:, i, i] = stay
        matrix[:, i, i ^ 1] = flip
        matrix[:, i, i + 6] = sleep
        matrix[:, i + 6, i + 6] = 1 - wake
        matrix[0, i + 6, i] = wake
        matrix[1, i + 6, :6] = wake / 6
    states = np.zeros((2, 12))
    states[:, :6] = 1 / 6
    odds = 0.0
    result = []
    for key, (a, b) in zip(keys, counts.tolist(), strict=True):
        result.append(1 / (1 + exp(-odds)))
        score = np.full(12, 0.5 ** (a + b))
        for j in range(6):
            grid = range(3, 13) if key[j // 2] == j % 2 else range(32, 51)
            score[j] = sum(
                (r / 100) ** a * ((100 - r) / 100) ** b
                for k in grid
                for r in (k, 100 - k)
            ) / (2 * len(grid))
        z = states @ (score**beta if wrong_power else score)
        odds = 0.8 * odds + log(z[0] / z[1])
        for j in (0, 1):
            states[j] = (states[j] * score**beta) @ matrix[j]
            states[j] /= states[j].sum()
    return np.array(result)


class RecheckTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6073)
        self.k = rng.integers(0, 2, size=(4, 24, 3))
        self.c = rng.multinomial(8, [0.5, 0.3, 0.2], size=(4, 24))[..., :2]
        self.theta = np.array([0.49, 0.025, 0.035, 0.45, 0.73, 1.7])

    def test_two_filters_against_scalar_reference(self):
        w = weights(self.k, self.c, self.theta)
        self.assertEqual(w.shape, (4, 24))
        self.assertEqual(w.dtype, np.float64)
        for i in range(4):
            expected = oracle(self.k[i], self.c[i], self.theta)
            np.testing.assert_allclose(w[i], expected, atol=2e-14, rtol=0)
        wrong = oracle(self.k[0], self.c[0], self.theta, wrong_power=True)
        self.assertGreater(np.max(np.abs(w[0] - wrong)), 1e-4)

    def test_pre_observation_and_symmetry(self):
        w = weights(self.k, self.c, self.theta)
        # A state first sleeps after one signal, reactivates after two,
        # and can affect the likelihood comparison on the third signal.
        np.testing.assert_allclose(w[:, :3], 0.5, rtol=0, atol=1e-14)
        for t in (0, 3, 14, 23):
            k, c = self.k.copy(), self.c.copy()
            k[:, t:] = 1 - k[:, t:]
            c[:, t:] = [0, 8]
            np.testing.assert_array_equal(
                weights(k, c, self.theta)[:, : t + 1], w[:, : t + 1]
            )
        np.testing.assert_allclose(
            weights(self.k[:, :, [2, 0, 1]], self.c[:, :, ::-1], self.theta),
            w,
            rtol=0,
            atol=1e-14,
        )

    def test_empty_groups_discount_past_evidence(self):
        c = self.c.copy()
        c[:, 12:] = 0
        w = weights(self.k, c, self.theta)
        odds = np.log(w / (1 - w))
        np.testing.assert_allclose(
            odds[:, 13:], 0.8 * odds[:, 12:-1], atol=3e-15, rtol=0
        )
        np.testing.assert_allclose(
            weights(self.k, 0 * c, self.theta), 0.5, atol=1e-14, rtol=0
        )

    def test_invalid(self):
        for k in (self.k[0], self.k + 1, self.k[:, :23], self.k.astype(float)):
            with self.assertRaises(ValueError):
                weights(k, self.c, self.theta)
        for c in (self.c[:1], self.c * 0 + 5, -self.c, self.c.astype(float)):
            with self.assertRaises(ValueError):
                weights(self.k, c, self.theta)
        for t in (
            self.theta[:4],
            self.theta * 2,
            np.ones(6),
            [*self.theta[:5], np.nan],
            [*self.theta[:4], 1, 1],
            [*self.theta[:5], 0],
        ):
            with self.assertRaises(ValueError):
                weights(self.k, self.c, t)
