"""R7896 synthetic audit weights and direct replay of three noisy sources."""

import unittest
from math import comb

import numpy as np
import rtm_repair_memopreciseaudit_verify as verifier


def _law(p):
    return np.array([comb(12, i) * p**i * (1 - p) ** (12 - i) for i in range(13)])


def _policy():
    rates = np.array([[0.25, 0.1], [0.1, 0.25], [0.45, 0.05], [0.05, 0.45], [0.2, 0.2]])
    error = np.array([0.0, 0.1, 0.25, 0.45])
    action = np.zeros((5, 4, 6, 3, 2))
    a, b, c = np.indices((13, 13, 13))
    for i, j in np.ndindex(5, 4):
        mass = _law(rates[i, 0])[a] * _law(rates[i, 1])[b] * _law(error[j])[c]
        for k, selected in np.ndindex(6, 2):
            left = selected == 0
            first = (a > b) + 0.5 * (a == b)
            weight = mass * (first if left else 1 - first)
            accept = np.full_like(a, k != 2, dtype=bool)
            if k in (0, 3, 4):
                accept = c < np.maximum(a, b)
            if k >= 4:
                u = np.where(accept & left, c, a)
                v = np.where(accept & (not left), c, b)
                flip = (u < v) + 0.5 * (u == v)
            else:
                flip = accept & left & (k in (0, 1))
            for slot, use in ((0, ~accept), (selected + 1, accept)):
                action[i, j, k, slot, 0] += (weight * use * (1 - flip)).sum()
                action[i, j, k, slot, 1] += (weight * use * flip).sum()
    return {"rates": rates, "error": error, "action": action}


def _example():
    x = _policy()
    v = np.random.default_rng(7896).integers(-1, 2, (2, 64, 2, 2, 2, 17), dtype=np.int8)
    v[..., 0] = 1 - 2 * np.arange(2)
    v[..., 5] = 1 - 2 * np.arange(2)[:, None]
    v[..., 16] = 0
    scores = np.zeros((2, 64, 5, 4, 17, 6))
    a, b = x["rates"].T[:, :, None]
    c = x["error"]
    for t, j, h, k, w in np.ndindex(2, 2, 2, 2, 2):
        mass = (
            0.25
            * (a if h != t else 1 - a)
            * (b if k != t else 1 - b)
            * (c if w != t else 1 - c)
        )
        for slot, pair in enumerate(((h, k), (w, k), (h, w))):
            for flip in range(2):
                first, last = pair[::-1] if flip else pair
                vote = v[:, :, j ^ flip, first, last]
                hit = (vote == 1 - 2 * t) + 0.5 * (vote == 0)
                p = mass[..., None] * x["action"][..., slot, flip]
                scores += hit[:, :, None, None, :, None] * p[:, :, None, :]
    groups = scores.reshape(2, 16, 4, 5, 4, 17, 6).mean(2)
    return {"vote": v}, x, {"groups": groups, "summary": groups.mean((1, 2, 3))}


class TestPreciseAudit(unittest.TestCase):
    def test_policy_ties_and_rejections(self):
        tie = verifier._routes(4, 4, 4) / 4
        np.testing.assert_array_equal(tie[0, 0], [1, 0])
        np.testing.assert_array_equal(tie[1, 1:], [[0, 0.5], [0.5, 0]])
        np.testing.assert_array_equal(tie[4, 0], [0.5, 0.5])
        np.testing.assert_array_equal(tie[5, 1:], 0.25)
        reject = verifier._routes(1, 3, 5) / 4
        np.testing.assert_array_equal(reject[4, 0], [0, 1])
        np.testing.assert_array_equal(reject[5, 2], [0, 1])
        accept = verifier._routes(8, 2, 2) / 4
        np.testing.assert_array_equal(accept[0, 1], [0, 1])
        np.testing.assert_array_equal(accept[3, 1], [1, 0])
        np.testing.assert_array_equal(accept[4, 1], [0.5, 0.5])

    def test_direct_replay(self):
        z, x, y = _example()
        result = verifier.verify(z, x, y)
        g = result["groups"]
        np.testing.assert_allclose(g[..., 16, :], 0.5)
        np.testing.assert_allclose(g[0, 0, 2, :, 0, 1], 1 - x["error"])
        np.testing.assert_allclose(g[1, 1, 1, :, 5, 2], 0.9)
        np.testing.assert_allclose(g[1, 1, 1, :, 0, 2], 0.75)
        # A perfect recheck can still be rejected when all counts are zero.
        # The random tie order then leaves .25 instead of .125 error last.
        np.testing.assert_allclose(
            g[1, 1, 3, 0, 0, 5] - g[1, 1, 3, 0, 0, 4], 0.125 * (0.95 * 0.55) ** 12
        )

    def test_corruption(self):
        z, x, y = _example()
        x["action"][4, 3, 4, 0, 1] += 0.05
        with self.assertRaisesRegex(AssertionError, "action"):
            verifier.verify(z, x, y)
        x["action"][4, 3, 4, 0, 1] -= 0.05
        y["groups"][1, 15, 3, 3, 16, 5] += 0.01
        with self.assertRaisesRegex(AssertionError, "groups"):
            verifier.verify(z, x, y)
