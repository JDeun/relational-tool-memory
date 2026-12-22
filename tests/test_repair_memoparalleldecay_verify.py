"""Synthetic schedule and vote checks for R7926."""

import unittest
from functools import lru_cache

import numpy as np
import rtm_repair_memoparalleldecay_verify as verifier
from rtm_repair_memoparalleldecay_policy import policy
from rtm_repair_memoparalleldecay_score import evaluate


@lru_cache(maxsize=1)
def _example():
    rates = np.array([[5, 2], [2, 5], [9, 1], [1, 9], [4, 4]]) / 20
    x = policy({"rates": rates, "cost": np.array([17, 70]) / 256})
    votes = np.random.default_rng(7926).integers(
        -1, 2, (2, 64, 2, 2, 2, 19), dtype=np.int8
    )
    votes[..., 0] = 1 - 2 * np.arange(2)[:, None]
    votes[..., 1] = 1 - 2 * np.arange(2)
    votes[..., 2] = votes[..., 0] * votes[..., 1]
    votes[..., 3] = 0
    votes[..., 4] = 1 - 2 * np.arange(2)[:, None, None]
    votes[1, :4] *= -1
    z = {"vote": votes}
    return z, x, evaluate(z, x)


class TestParallelDecayVerify(unittest.TestCase):
    def test_exact_forecasts_and_counts(self):
        _, x, _ = _example()
        fresh = verifier._policy()
        for name, value in fresh.items():
            np.testing.assert_array_equal(value, x[name])
        np.testing.assert_array_equal(
            fresh["forecast"][8, 0], [3 / 8, 1 / 6, 9 / 14, 17 / 42]
        )
        # The recent-only rule must be invariant to all five early rates.
        recent = fresh["action"][:, :, 1].reshape(5, 5, 5, 3, 2)
        for row in range(1, 5):
            np.testing.assert_array_equal(recent[:, 0], recent[:, row])

    def test_replay_and_history_weights(self):
        z, x, y = _example()
        result = verifier.verify(z, x, y)
        g = result["groups"]
        self.assertEqual(g.shape, (2, 16, 5, 25, 19, 4))
        np.testing.assert_allclose(g[..., 2:5, :], 0.5, atol=1e-12, rtol=0)
        # Readers 0 and 1 copy the first or last value of the retained pair.
        a, b = x["rates"].T[:, :, None, None]
        c = x["current"][:, None]
        keep, left, right = (
            x["action"][..., i, j] for i, j in ((0, 0), (1, 1), (2, 0))
        )
        np.testing.assert_allclose(
            g[0, 0, :, :, 0], (keep + right) * (1 - a) + left * (1 - b)
        )
        np.testing.assert_allclose(g[1, 0, :, :, 1], keep * b + (left + right) * c)
        stable, rising, falling = np.moveaxis(result["byHistory"], 1, 0)
        np.testing.assert_allclose(
            result["summary"], (stable + 2 * rising + 2 * falling) / 5
        )

    def test_corruption(self):
        z, x, y = _example()
        for key in (
            "cost",
            "rates",
            "old",
            "current",
            "forecast",
            "action",
            "groups",
            "summary",
            "byHistory",
            "calls",
        ):
            with self.subTest(field=key), self.assertRaisesRegex(AssertionError, key):
                altered = (x if key in x else y)[key].copy()
                altered.flat[0] += 0.01
                if key in x:
                    verifier.verify(z, {**x, key: altered}, y)
                else:
                    verifier.verify(z, x, {**y, key: altered})
        with self.assertRaisesRegex(ValueError, "decisions"):
            verifier.verify({"vote": z["vote"][..., :-1]}, x, y)
