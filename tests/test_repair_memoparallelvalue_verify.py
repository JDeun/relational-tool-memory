"""Synthetic posterior decisions and reader scores for R7929."""

import unittest
from functools import lru_cache

import numpy as np
import rtm_repair_memoparallelvalue_policy as policy
import rtm_repair_memoparallelvalue_verify as verifier
from rtm_repair_memoparallelvalue_score import evaluate


@lru_cache(maxsize=1)
def _example():
    base = policy.parent.policy(
        {
            "cost": np.array([17, 70]) / 256,
            "rates": np.array([[5, 2], [2, 5], [9, 1], [1, 9], [4, 4]]) / 20,
        }
    )
    x = policy.policy(base)
    v = np.random.default_rng(7929).integers(-1, 2, (2, 64, 2, 2, 2, 19), dtype=np.int8)
    v[0, :4, ..., 3] = 1 - 2 * np.arange(2)[:, None]
    v[1, :4, ..., 3] = 1 - 2 * np.arange(2)
    v[:, 4:8, ..., 3] = 0
    z = {"vote": v}
    return z, x, evaluate(z, x)


class TestParallelValueVerify(unittest.TestCase):
    def test_all_posterior_decisions(self):
        _, x, _ = _example()
        expected, _, tickets = verifier._policy()
        actual = policy.route(x["paired"], x["estimate"], x["cost"])
        np.testing.assert_array_equal(tickets, 2 * actual)
        np.testing.assert_array_equal(
            (tickets[..., 1] == 1).sum((0, 1)), [117, 117, 39]
        )
        for name, a in expected.items():
            np.testing.assert_allclose(a, x[name], rtol=0, atol=1e-12)
        # Independent redraws make earlier counts irrelevant. Under full
        # persistence only the total count across both periods matters.
        estimate = expected["estimate"]
        for row in estimate[0]:
            np.testing.assert_array_equal(row, estimate[0, 0])
        total = np.add.outer(np.arange(9), np.arange(5))
        for k in range(13):
            self.assertEqual(np.ptp(estimate[2, total == k]), 0)

    def test_tickets(self):
        keep, first, last = np.array([[5, 5, 5], [6, 5, 5], [6, 5, 7], [6, 8, 5]]).T
        np.testing.assert_array_equal(
            verifier._tickets(keep, first, last),
            [[2, 0, 0], [0, 1, 1], [0, 2, 0], [0, 0, 2]],
        )

    def test_scoring(self):
        z, x, y = _example()
        result = verifier.verify(z, x, y)
        self.assertEqual(result["value"][0], 0)
        np.testing.assert_array_equal(result["excess"].diagonal(), 0)
        self.assertTrue((result["excess"] >= 0).all())
        g = result["groups"]
        np.testing.assert_array_equal(g[:, 1], 0.5)
        # The first family copies one retained position per model, so
        # the error costs reconstruct the full expected loss.
        reconstructed = (17 * (1 - g[0, 0]) + 70 * (1 - g[1, 0])) / 256
        np.testing.assert_allclose(reconstructed, result["loss"], atol=1e-12, rtol=0)

    def test_corruption(self):
        z, x, y = _example()
        for source in (x, y):
            for key, original in source.items():
                with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                    altered = original.copy()
                    altered.flat[-1] += 0.01
                    if source is x:
                        verifier.verify(z, {**x, key: altered}, y)
                    else:
                        verifier.verify(z, x, {**y, key: altered})
        with self.assertRaisesRegex(ValueError, "decisions"):
            verifier.verify({"vote": z["vote"][..., :-1]}, x, y)
