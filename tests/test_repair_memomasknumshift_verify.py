"""Synthetic posterior-loss oracle and direct refresh replay for R7914."""

import unittest
from fractions import Fraction
from functools import lru_cache

import numpy as np
import rtm_repair_memomasknumshift_verify as verifier
import test_repair_memoprecisedrift_verify as prior


def _oracle(cost):
    old = prior._policy()
    rates, errors = old["rates"], old["error"]
    i, j, h, k = np.indices((13, 13, 9, 5)).reshape(4, -1)
    hist = np.empty((2, 5, 4, len(i)))
    for drift, p, r in np.ndindex(2, 5, 4):
        e, f = rates[p]
        c = errors[r]
        hist[drift, p, r] = (
            prior._law(12, e)[i]
            * prior._law(12, f)[j]
            * prior._law(8, 0.45 - c if drift else c)[h]
            * prior._law(4, c)[k]
        )
    actions = np.zeros((2, 5, 4, 6, 3, 2))
    a, b = cost
    u, v = (i + 1) / 14, (j + 1) / 14
    for method in range(6):
        if method < 4:
            c = old["forecast"][h, k, method]
            keep = a * u + b * v
            left = a * v + b * c
            right = a * u + b * c
            call = np.minimum(left, right) < keep - 1e-12
            first = (left < right - 1e-12) + 0.5 * (abs(left - right) < 1e-12)
        else:
            call = np.full(i.shape, method == 5, dtype=bool)
            first = (i > j) + 0.5 * (i == j)
        actions[..., method, 0, 0] = hist @ (~call)
        actions[..., method, 1, 1] = hist @ (call * first)
        actions[..., method, 2, 0] = hist @ (call * (1 - first))
    return {"rates": rates, "error": errors, "action": actions}


@lru_cache(maxsize=1)
def _example():
    cost = np.array([0.125, 0.375])
    x = _oracle(cost)
    v = np.random.default_rng(7914).integers(-1, 2, (2, 64, 2, 2, 2, 19), dtype=np.int8)
    v[..., 0] = 1 - 2 * np.arange(2)
    v[..., 3] = 1 - 2 * np.arange(2)[:, None]
    v[..., 18] = 0
    g = np.zeros((2, 16, 2, 5, 4, 19, 6))
    a, b = x["rates"].T[:, :, None]
    c = x["error"]
    for j, t, h, k, w in np.ndindex(2, 2, 2, 2, 2):
        mass = (
            0.25
            * (a if h != t else 1 - a)
            * (b if k != t else 1 - b)
            * (c if w != t else 1 - c)
        )
        for slot, flip, first, last in ((0, 0, h, k), (1, 1, k, w), (2, 0, h, w)):
            vote = v[:, :, j ^ flip, first, last]
            hit = (vote == 1 - 2 * t) + 0.5 * (vote == 0)
            value = hit.reshape(2, 16, 4, 19).mean(2)
            prob = mass[..., None] * x["action"][..., slot, flip]
            g += value[:, :, None, None, None, :, None] * prob[..., None, :]
    return (
        {"vote": v},
        {"cost": cost},
        x,
        {"groups": g, "summary": g.mean((1, 2, 3, 4))},
    )


class TestMaskNumShift(unittest.TestCase):
    def test_posterior_actions_and_replay(self):
        z, prior_cost, x, y = _example()
        g = verifier.verify(z, prior_cost, x, y)["groups"]
        np.testing.assert_allclose(g[..., 18, :], 0.5)
        np.testing.assert_allclose(g[0, 0, 0, 2, :, 0, 5], 1 - x["error"])
        np.testing.assert_allclose(g[1, 1, 1, 1, :, 3, 4], 0.9)
        np.testing.assert_allclose(
            g[:, :, 0, ..., [2, 4, 5]], g[:, :, 1, ..., [2, 4, 5]], atol=1e-12
        )

    def test_threshold_and_skip_ties(self):
        verifier._check_threshold(1, 3)
        # i=8, j=2 implies a cutoff of 4 for the effective recheck count.
        route = verifier._routes(1, 3, 8, 2, [4, Fraction(39, 10), 5, 0])
        np.testing.assert_array_equal(route[:, 0, 0], [2, 0, 2, 0, 2, 0])
        np.testing.assert_array_equal(route[:, 1, 1], [0, 2, 0, 2, 0, 2])
        tie = verifier._routes(1, 3, 4, 4, [4, 3, 2, 5])
        np.testing.assert_array_equal(tie[0, 0, 0], 2)
        np.testing.assert_array_equal(tie[1, 1, 1], 1)
        np.testing.assert_array_equal(tie[1, 2, 0], 1)

    def test_corruption(self):
        z, cost, x, y = _example()
        with self.assertRaisesRegex(AssertionError, "action"):
            verifier.verify(z, {"cost": np.array([0.375, 0.375])}, x, y)
        with self.assertRaisesRegex(AssertionError, "groups"):
            verifier.verify(z, cost, x, {**y, "groups": y["groups"][:, :, ::-1]})
