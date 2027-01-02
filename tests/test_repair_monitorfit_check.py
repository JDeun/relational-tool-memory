"""R7332. Check the posterior table against scalar synthetic decisions."""

import math
import unittest
from itertools import product

import numpy as np
from rtm_repair_monitorfit_check import rebuild

_H = ((1, 1), (-1, -1), (-1, 1), (1, -1))


def _mass(n, k, p):
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)


def _scalar(c, k, w, v, b, q):
    reply = _H[w][v] * (1 - 2 * b)
    total = p_sum = e_sum = 0.0
    weight = [0.0] * 4
    for p, e in product((0.25, 0.5, 0.7, 0.95), (0.05, 0.2, 0.35)):
        prob = (p, *((1 - p) / 3,) * 3)
        mismatch = sum(prob[i] * (e if _H[i][v] > 0 else 1 - e) for i in range(4))
        mass = _mass(16, c, e) * _mass(15, k, mismatch)
        total += mass
        p_sum += mass * p
        e_sum += mass * e
        for i, (first, second) in enumerate(_H):
            belief = q if first == second else 1 - q
            evidence = 1 - e if _H[i][v] == reply else e
            weight[i] += mass * belief * prob[i] * evidence
    result = list(_H[w])
    for j in range(2):
        positive = sum(weight[i] for i in range(4) if _H[i][j] == 1)
        if positive / sum(weight) < 0.5 - 1e-12:
            result[j] *= -1
    return (p_sum / total, e_sum / total), _H.index(tuple(result))


class MonitorFitCheck(unittest.TestCase):
    def setUp(self):
        self.q = np.random.default_rng(7332).random((8, 4, 16))
        self.q[0] = 0
        self.q[1] = 1
        signs = np.array(_H)[:, :, None, None] * np.array([1, -1])[:, None]
        self.matches = np.broadcast_to(signs, (8, 4, 2, 2, 16)).copy()

    def test_scalar_reference(self):
        f = rebuild(self.q, self.matches)
        self.assertEqual(f["mean"].shape, (17, 16, 8, 2))
        self.assertEqual(f["state"].shape, (8, 17, 16, 4, 2, 2, 16, 8))
        for panel, w, v, b in np.ndindex(8, 4, 2, 2):
            slot = panel + 2 * w + v
            c = (2 * slot + b) % 17
            k = (3 * slot + b) % 16
            expected, code = _scalar(c, k, w, v, b, self.q[panel, w, slot])
            np.testing.assert_allclose(f["mean"][c, k, 0], expected, rtol=1e-13)
            self.assertEqual(f["state"][panel, c, k, w, v, b, slot, 0], code)

    def test_controls_and_dependence(self):
        f = rebuild(self.q, self.matches)
        mean, state = f["mean"], f["state"]
        np.testing.assert_array_equal(mean[:, :, 0], mean[:, :, 7])
        np.testing.assert_array_equal(mean[:, :, 5:7], -1)
        self.assertTrue(np.any(state[..., 0] != state[..., 7]))
        for action in (1, 3, 4):
            self.assertTrue((state[..., action] == state[:, :1, ..., action]).all())
            self.assertTrue((mean[:, :, action] == mean[:1, :, action]).all())
        for action in (2, 4):
            self.assertTrue((state[..., action] == state[:, :, :1, ..., action]).all())
            self.assertTrue((mean[:, :, action] == mean[:, :1, action]).all())
        np.testing.assert_allclose(mean[:, :, 2, 0], 0.7)
        np.testing.assert_allclose(mean[:, :, 3, 1], 0.2)
        for w, v, b in np.ndindex(4, 2, 2):
            np.testing.assert_array_equal(state[:, :, :, w, v, b, :, 5], w)
            sign = list(_H[w])
            sign[v] = 1 - 2 * b
            np.testing.assert_array_equal(
                state[:, :, :, w, v, b, :, 6], _H.index(tuple(sign))
            )

    def test_fixed_prior_ties(self):
        # At q=.5 and prior (.7,.1,.1,.1), a negative reply gives
        # marginal .5 to the checked sign. Exact ties preserve the archive.
        f = rebuild(np.full_like(self.q, 0.5), self.matches)
        np.testing.assert_array_equal(f["state"][..., 4], f["state"][..., 5])

    def test_bad_observations(self):
        with self.assertRaises(ValueError):
            rebuild(self.q[:7], self.matches)
        with self.assertRaises(ValueError):
            rebuild(self.q, self.matches[:, :, :, :1])
        self.matches[1, 2, 1, 1, 8] *= -1
        with self.assertRaises(ValueError):
            rebuild(self.q, self.matches)
        self.matches[1, 2, 1, 1, 8] *= -1
        self.q[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            rebuild(self.q, self.matches)
