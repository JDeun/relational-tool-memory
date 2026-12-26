"""Independent synthetic enumeration for a single noiseless recheck."""

import unittest
from functools import lru_cache
from math import comb

import numpy as np
import rtm_repair_memoseparatecheck_policy as policy
import rtm_repair_memoseparatecheck_verify as v
import test_repair_memoseparate_verify as fixture


def _explicit(votes, x):
    # Look up each possible corrected vote rather than deriving residual
    # error probabilities. Average the audit counts within each profile.
    def counts(p):
        return np.array([comb(12, i) * p**i * (1 - p) ** (12 - i) for i in range(13)])

    scores = np.zeros((2, 64, 5, 17, 6))
    for idx, (e, f) in enumerate(x["rates"]):
        law = np.outer(counts(e), counts(f)).ravel()
        for profile in range(3):
            mask = x["profile"] == profile
            weight = law[mask].sum()
            past = np.tensordot(law[mask], x["choice"][:, mask], axes=(0, 1)) / 2
            for order, t, h, b in np.ndindex(2, 2, 2, 2):
                prob = (e if h != t else 1 - e) * (f if b != t else 1 - f) / 4

                def credit(a, k, profile=profile, order=order, t=t):
                    answer = votes[:, profile, :, order, a, k]
                    return (answer == 1 - 2 * t) + 0.5 * (answer == 0)

                old = past[:, :, order, h, b, None, :]
                scores[:, :, idx, :, :5] += prob * (
                    old * credit(t, b)[..., None]
                    + (weight - old) * credit(h, t)[..., None]
                )
                scores[:, :, idx, :, 5] += prob * weight * credit(h, b)
    return scores.reshape(2, 16, 4, 5, 17, 6).mean(2)


@lru_cache(maxsize=1)
def _example():
    d, _, _, z, _ = fixture._example()
    x = policy.policy(d, z)
    g = _explicit(z["vote"], x)
    return d, z, x, {"groups": g, "summary": g.mean((1, 2))}


class Check(unittest.TestCase):
    def test_enumeration(self):
        d, z, x, y = _example()
        verified = v.verify(d, z, x, y)
        self.assertEqual(verified["groups"].shape, (2, 16, 5, 17, 6))
        np.testing.assert_allclose(
            verified["summary"], y["summary"], rtol=0, atol=1e-12
        )

    def test_one_slot(self):
        _, z, x, _ = _example()
        votes = np.zeros_like(z["vote"])
        votes[..., 0] = 1 - 2 * np.arange(2)[:, None]
        votes[..., 1] = 1 - 2 * np.arange(2)
        g = v._scores(votes, x)["groups"]
        np.testing.assert_allclose(g[0, 0, :, :2, 5], 1 - x["rates"])
        np.testing.assert_allclose(g[0, 0, :, :2, 1], 1 - 0.5 * x["rates"])
        np.testing.assert_allclose(g[..., 2:, :], 0.5)

    def test_risk_and_impact_ties(self):
        d, z, _, _ = _example()
        m = z["margins"].copy()
        m[..., 0] = 0
        m[..., 14] = 2e-12
        m[..., 15] = 0.5e-12
        changed = {**z, "margins": m, "vote": np.sign(m).astype(np.int8)}
        changed["vote"][abs(m) <= 1e-12] = 0
        x = v._allocation(d, changed)
        np.testing.assert_array_equal(x["choice"][:, 0, ..., 0], 1)
        np.testing.assert_array_equal(x["choice"][:, 0, ..., 3], 2)
        np.testing.assert_array_equal(x["choice"][:, -1, ..., 0], 2)

    def test_corruption(self):
        d, z, x, y = _example()
        for j in range(5):
            choices = x["choice"].copy()
            choices[0, 33, 2, 0, 0, 1, j] = (1 + choices[0, 33, 2, 0, 0, 1, j]) % 3
            with self.subTest(j=j), self.assertRaisesRegex(AssertionError, "choice"):
                v.verify(d, z, {**x, "choice": choices}, y)
        with self.assertRaisesRegex(AssertionError, "profile"):
            v.verify(d, z, {**x, "profile": x["profile"][::-1]}, y)
        with self.assertRaisesRegex(AssertionError, "groups"):
            v.verify(d, z, x, {**y, "groups": y["groups"][..., ::-1]})
