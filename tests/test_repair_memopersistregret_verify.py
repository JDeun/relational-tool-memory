"""Check the minimax certificate using only synthetic votes and audit laws."""

import unittest
from functools import lru_cache

import numpy as np
import rtm_repair_memoparalleldecay_policy as decay
import rtm_repair_memoparallelvalue_policy as value
import rtm_repair_memopersistregret_policy as policy
import rtm_repair_memopersistregret_verify as verifier
from rtm_repair_memopersistregret_score import evaluate


@lru_cache(maxsize=1)
def _example():
    d = decay.policy(
        {
            "cost": np.array([17, 70]) / 256,
            "rates": np.array([[5, 2], [2, 5], [9, 1], [1, 9], [4, 4]]) / 20,
        }
    )
    x = policy.policy(value.policy(d))
    votes = np.random.default_rng(7938).integers(
        -1, 2, (2, 64, 2, 2, 2, 19), dtype=np.int8
    )
    votes[0, :4, ..., 3] = 1 - 2 * np.arange(2)[:, None]
    votes[1, :4, ..., 3] = 1 - 2 * np.arange(2)
    votes[:, 4:8, ..., 3] = 0
    z = {"vote": votes}
    return z, x, evaluate(z, x)


class TestPersistRegretVerify(unittest.TestCase):
    def test_lower_bound_and_replay(self):
        z, x, y = _example()
        result = verifier.verify(z, x, y)
        np.testing.assert_allclose(result["lower"], result["upper"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            result["excess"][[0, 2], -1], result["lower"], atol=1e-12, rtol=0
        )
        self.assertLessEqual(result["upper"], min(result["worst"][:3]))
        g = result["groups"]
        np.testing.assert_array_equal(g[:, 1], 0.5)
        cost = (17 * (1 - g[0, 0]) + 70 * (1 - g[1, 0])) / 256
        np.testing.assert_allclose(cost, result["loss"], atol=1e-12, rtol=0)
        # A pure endpoint has a zero lower bound since one policy can
        # optimize all its histories at once. It cannot certify this rule.
        for rho in (0.0, 1.0):
            changed = {**x, "rho": np.asarray(rho)}
            self.assertEqual(verifier._certificate(changed)[1], 0)
            with self.assertRaisesRegex(AssertionError, "Minimax gap"):
                verifier.verify(z, changed, y)

    def test_inconsistent_or_dominated_schedule(self):
        z, x, y = _example()
        never = np.zeros_like(x["weights"])
        never[..., 0] = 1
        with self.assertRaisesRegex(AssertionError, "action"):
            verifier.verify(z, {**x, "weights": never}, y)
        # Supply matching aggregates and scores for the same inferior rule.
        # Agreement between files alone cannot establish minimax optimality.
        action = x["action"].copy()
        action[:, :, 3] = 0
        action[:, :, 3, 0, 0] = 1
        changed = {**x, "weights": never, "action": action}
        with self.assertRaisesRegex(AssertionError, "Minimax gap"):
            verifier.verify(z, changed, evaluate(z, changed))

    def test_invalid_probabilities(self):
        _, x, _ = _example()
        for rho in (-0.1, 1.1, np.nan, [0.5]):
            with self.assertRaisesRegex(ValueError, "rho"):
                verifier._certificate({**x, "rho": rho})
        weights = x["weights"]
        for invalid in (
            weights[:, :-1],
            weights / 2,
            -weights,
            np.full_like(weights, np.nan),
        ):
            with self.assertRaisesRegex(ValueError, "weights"):
                verifier._certificate({**x, "weights": invalid})

    def test_corrupt_scores_and_controls(self):
        z, x, y = _example()
        for key in ("action", "prior", "cost", *y):
            with self.subTest(field=key), self.assertRaisesRegex(AssertionError, key):
                altered = (x if key in x else y)[key].copy()
                altered.flat[0] += 0.01
                if key in x:
                    verifier.verify(z, {**x, key: altered}, y)
                else:
                    verifier.verify(z, x, {**y, key: altered})
