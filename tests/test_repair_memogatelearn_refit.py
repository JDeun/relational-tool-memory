"""Synthetic replay of changed-only regressions, label ties and gate actions."""

import unittest
from functools import lru_cache

import numpy as np
import rtm_repair_memogatelearn_policy as policy
import rtm_repair_memogatelearn_refit as verify
import test_repair_memoseparate_verify as fixture


@lru_cache(maxsize=1)
def example():
    d, _, _, z, _ = fixture._example()
    weights, changed = policy.fit(d, z)
    margins = z["margins"].copy()
    for slot in (0, 1):
        key = d["testKey"][..., 0, :, :].copy()
        key[..., slot, :] = 0
        flat = key.reshape(-1, 57)
        for profile, (e, f) in enumerate(d["profiles"]):
            full = np.hstack((flat, flat * (1 - 2 * e), flat * (1 - 2 * f)))
            margins[:, profile, ..., 11 + slot] = (full @ z["coef"]).reshape(
                64, 2, 2, 2
            )
    votes = np.where(abs(margins) > 1e-12, np.sign(margins), 0).astype(np.int8)
    x = {**z, "margins": margins, "vote": votes, "profile": verify._profile()}
    # Synthetic raw logits were drawn independently, with no collisions.
    d = {**d, "runs": np.arange(576).reshape(64, 3, 3)}
    actions = policy.apply(d, x, weights)
    return d, z, x, weights, changed, actions


class GateRefit(unittest.TestCase):
    def test_transfer(self):
        d, z, x, w, changed, actions = example()
        actual = verify.verify_fit(d, z, w, changed)
        np.testing.assert_allclose(actual, changed, atol=1e-12, rtol=0)
        self.assertTrue(np.any(actual > 0))
        np.testing.assert_array_equal(verify.verify_actions(d, x, w, actions), actions)

    def test_rejects_wrong_subset(self):
        d, z, _, w, changed, _ = example()
        wrong = w.copy()
        wrong[0, 0] = w[0, 2]
        with self.assertRaisesRegex(AssertionError, "constant slope"):
            verify.verify_fit(d, z, wrong, changed)
        wrong = w.copy()
        wrong[0, 0, 0, 0] += 1e-4
        with self.assertRaisesRegex(AssertionError, "gate coefficients"):
            verify.verify_fit(d, z, wrong, changed)

    def test_tied_verdict_and_nearly_tied_values(self):
        gain = np.array(
            [[0.1, 0.1 + 5e-13], [0.1, 0.1 + 2e-12], [1e-12, -1], [2e-12, 0]]
        )
        np.testing.assert_array_equal(
            verify._select(gain, np.array([1, 0, -1])), [0, 2, 0, 1]
        )
        np.testing.assert_array_equal(
            verify._select(gain, np.array([0, 0, -1])), [2, 2, 0, 0]
        )

    def test_empty_and_degenerate_fits(self):
        x = np.ones((3, 7))
        y = np.array([0.5, 0, -0.5])
        weight = np.array([0.01, 0.02, 0.01])
        coef = np.zeros(14)
        verify._refit(x, y, weight, coef)
        verify._refit(x[:0], y[:0], weight[:0], coef)
        coef[0] = 0.1
        with self.assertRaisesRegex(AssertionError, "empty fit"):
            verify._refit(x[:0], y[:0], weight[:0], coef)

    def test_corruption(self):
        d, _, x, w, _, actions = example()
        wrong = actions.copy()
        wrong[2, 0, 0, 0, 0, 0, 2] = (wrong[2, 0, 0, 0, 0, 0, 2] + 1) % 3
        with self.assertRaisesRegex(AssertionError, "actions"):
            verify.verify_actions(d, x, w, wrong)
