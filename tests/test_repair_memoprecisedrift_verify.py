"""Synthetic drift audit replay by beta integrals and explicit outcome enumeration."""

import unittest
from functools import lru_cache
from math import comb, factorial

import numpy as np
import rtm_repair_memoprecisedrift_verify as verifier
import test_repair_memopreciseaudit_verify as prior


def _beta(k, n):
    return factorial(k) * factorial(n - k) / factorial(n + 1)


def _law(n, p):
    return np.array([comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)])


def _policy():
    rates = np.array([[0.25, 0.1], [0.1, 0.25], [0.45, 0.05], [0.05, 0.45], [0.2, 0.2]])
    error = np.array([0.0, 0.1, 0.25, 0.45])
    forecast = np.empty((9, 5, 4))
    for i, j in np.ndindex(9, 5):
        u, v = _beta(i + j, 12), _beta(i, 8) * _beta(j, 4)
        shared, recent = (1 + i + j) / 14, (1 + j) / 6
        forecast[i, j] = (
            (u * shared + v * recent) / (u + v),
            shared,
            recent,
            (shared + recent) / 2,
        )
    a, b, i, j = np.indices((13, 13, 9, 5)).reshape(4, -1)
    hist = np.empty((2, 5, 4, len(a)))
    for drift, p, k in np.ndindex(2, 5, 4):
        u, v = rates[p]
        r = error[k]
        hist[drift, p, k] = (
            _law(12, u)[a]
            * _law(12, v)[b]
            * _law(8, 0.45 - r if drift else r)[i]
            * _law(4, r)[j]
        )
    action = np.zeros((2, 5, 4, 6, 3, 2))
    for k, source in np.ndindex(6, 2):
        left = (a + 1) / 14
        right = (b + 1) / 14
        first = (a > b) + 0.5 * (a == b)
        prob = first if source == 0 else 1 - first
        proposed = forecast[i, j, k if k < 4 else 1]
        accept = (proposed < np.maximum(left, right) - 1e-12) & (k != 5)
        if k < 4:
            old = np.where(accept & (source == 0), proposed, left)
            recent = np.where(accept & (source == 1), proposed, right)
            flip = (old < recent - 1e-12) + 0.5 * (abs(old - recent) < 1e-12)
        else:
            flip = accept & (source == 0)
        for slot, take in ((0, ~accept), (source + 1, accept)):
            action[..., k, slot, 0] += hist @ (prob * take * (1 - flip))
            action[..., k, slot, 1] += hist @ (prob * take * flip)
    return {"rates": rates, "error": error, "action": action, "forecast": forecast}


@lru_cache(maxsize=1)
def _example():
    x = _policy()
    v = np.random.default_rng(7899).integers(-1, 2, (2, 64, 2, 2, 2, 17), dtype=np.int8)
    v[..., 0] = 1 - 2 * np.arange(2)
    v[..., 5] = 1 - 2 * np.arange(2)[:, None]
    v[..., 16] = 0
    groups = np.zeros((2, 16, 2, 5, 4, 17, 6))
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
                score = (
                    ((vote == 1 - 2 * t) + 0.5 * (vote == 0))
                    .reshape(2, 16, 4, 17)
                    .mean(2)
                )
                weight = mass[..., None] * x["action"][..., slot, flip]
                groups += score[:, :, None, None, None, :, None] * weight[..., None, :]
    return {"vote": v}, x, {"groups": groups, "summary": groups.mean((1, 2, 3, 4))}


class TestPreciseDrift(unittest.TestCase):
    def test_history_independence_and_ties(self):
        x = verifier._policy()
        stable = x["action"][0]
        old = prior._policy()["action"]
        np.testing.assert_allclose(
            stable[:, :, [1, 4, 5]], old[:, :, [4, 0, 2]], atol=1e-12
        )
        np.testing.assert_allclose(
            x["action"][0, :, :, [2, 5]], x["action"][1, :, :, [2, 5]], atol=1e-12
        )
        np.testing.assert_allclose(x["forecast"][::-1, ::-1], 1 - x["forecast"])
        np.testing.assert_array_equal(x["forecast"][4, 2], 0.5)
        routes = verifier._routes(6, 6, (6, 6, 6, 6)) / 4
        np.testing.assert_array_equal(routes[:4, 0], 0.5)
        np.testing.assert_array_equal(routes[4:, 0], [[1, 0], [1, 0]])

    def test_direct_replay(self):
        out = verifier.verify(*_example())
        groups = out["groups"]
        np.testing.assert_allclose(groups[..., 16, :], 0.5)
        np.testing.assert_allclose(groups[1, 2, :, 1, :, 0, 5], 0.75)
        np.testing.assert_allclose(groups[0, 3, :, 1, :, 5, 5], 0.9)

    def test_corruption(self):
        z, x, y = _example()
        for name in ("forecast", "action"):
            broken = x[name].copy()
            broken.flat[-1] += 0.01
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                verifier.verify(z, {**x, name: broken}, y)
        with self.assertRaisesRegex(AssertionError, "groups"):
            verifier.verify(z, x, {**y, "groups": y["groups"][:, :, ::-1]})
