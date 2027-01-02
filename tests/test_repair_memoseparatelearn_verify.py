"""Synthetic objective, held-out choices and recheck value for R7965."""

import unittest
from functools import lru_cache

import numpy as np
import rtm_repair_memoseparatelearn_fit as fit
import rtm_repair_memoseparatelearn_verify as v
import test_repair_memoseparatecheck_verify as fixture


@lru_cache(maxsize=1)
def _example():
    import rtm_repair_memoseparatelearn_policy as policy
    import rtm_repair_memoseparatelearn_score as score

    d, z, a, saved = fixture._example()
    # Synthetic model predictions distinguish both implementations.
    runs = np.arange(64 * 3 * 3).reshape(64, 3, 3)
    d = {**d, "runs": runs}
    saved = {**saved, "returns": runs[:, :2, 1:]}
    x = policy.policy(d, z, a)
    return d, z, a, x, score.evaluate(d, z, saved, x)


class Learn(unittest.TestCase):
    def test_training_targets(self):
        mass, posterior = v._posterior()
        profile = np.ones(169, dtype=np.int8)
        h, b = np.indices((2, 2))
        for label, sign in ((h, 1), (b, -1)):
            vote = np.broadcast_to(1 - 2 * label, (3, 64, 2, 2, 2))
            y = v._training(vote, profile, posterior)[:, 0, 0]
            probability = np.where(label == 0, posterior[..., 1], posterior[..., 0])
            np.testing.assert_allclose(y, sign * probability, rtol=0, atol=1e-14)
            expected_rate = 0.21
            self.assertAlmostEqual((mass * y).sum(), sign * expected_rate, places=13)

    def test_constant_columns(self):
        mass, _ = v._posterior()
        target = np.full((169, 48, 2, 2, 2), 0.125)
        features = np.full((*target.shape, 7), 1e5)
        coef = np.zeros(14)
        coef[0] = 0.125
        v._stationary(features, target, mass, coef)
        # A nonzero slope and shifted offset fit the same training data,
        # but the protocol requires a zero coefficient on a constant.
        coef[1] = 1e-6
        coef[0] -= 0.1
        with self.assertRaisesRegex(AssertionError, "constant weights"):
            v._stationary(features, target, mass, coef)

    def test_fold_exclusion(self):
        rng = np.random.default_rng(7965)
        signals = rng.normal(size=(3, 64, 2, 2, 2, 3))
        votes = np.sign(signals[..., 0])
        choice, weights = fit.fit(signals, votes)
        votes[:, 16:32] *= -1
        other, updated = fit.fit(signals, votes)
        np.testing.assert_array_equal(weights[1], updated[1])
        np.testing.assert_array_equal(choice[:, 16:32], other[:, 16:32])
        self.assertGreater(np.max(abs(weights[2] - updated[2])), 1e-6)

    def test_full_replay(self):
        d, z, a, x, y = _example()
        result = v.verify(d, z, a, x, y)
        self.assertEqual(result["groups"].shape, (2, 16, 5, 17, 7))
        ref = fixture._example()[-1]["groups"]
        for current, previous in ((1, 1), (2, 0), (6, 5)):
            np.testing.assert_allclose(
                result["groups"][..., current], ref[..., previous], rtol=0, atol=1e-12
            )

    def test_refuses_weight_and_route_corruption(self):
        d, z, a, x, y = _example()
        for index in ((0, 0, 0, 0), (0, 0, 1, 13)):
            changed = x["weights"].copy()
            changed[index] += 1e-4
            with self.assertRaisesRegex(AssertionError, "weights"):
                v.verify(d, z, a, {**x, "weights": changed}, y)
        bad = x["choice"].copy()
        bad[0, 15, 34, 0, 1, 0, 1] = 0
        with self.assertRaisesRegex(AssertionError, "choice"):
            v.verify(d, z, a, {**x, "choice": bad}, y)
