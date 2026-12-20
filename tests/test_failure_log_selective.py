"""R5820. Synthetic joint-world checks for the shared order decision."""

import unittest
from itertools import product

import numpy as np
import rtm_failure_log_selective as s

TARGETS = np.array([[0, 0], [1, 0], [1, 1]])


def _individual_risk(p):
    # A paid item-level reply reveals one column for this item alone.
    losses = []
    for column in (None, 0, 1):
        risk = 0.0 if column is None else 0.04
        for cause, truth in enumerate(TARGETS):
            keep = (
                np.ones(3, bool)
                if column is None
                else TARGETS[:, column] == truth[column]
            )
            estimate = np.average(TARGETS[keep], axis=0, weights=p[keep])
            risk += p[cause] * np.mean((estimate - truth) ** 2)
        losses.append(risk)
    return min(losses)


def _reference(prior, z, q):
    """Enumerate both orderings and all 3**n cause tuples, using each log once."""
    n = len(z)
    joint = np.zeros((2, n, 3))
    indices = np.arange(n)
    for old, weight in enumerate((1 - q, q)):
        for causes in product(range(3), repeat=n):
            states = np.array(causes)
            expected = TARGETS[states, 0] ^ (1 - old)
            likelihood = np.where(expected == z, 0.75, 0.25)
            mass = weight * np.prod(prior[indices, states] * likelihood)
            joint[old, indices, states] += mass
    evidence = joint[:, 0].sum(-1)
    posterior = evidence / evidence.sum()
    skip = np.mean([_individual_risk(row / evidence.sum()) for row in joint.sum(0)])
    checked = (
        sum(
            posterior[j]
            * np.mean([_individual_risk(row / evidence[j]) for row in joint[j]])
            for j in (0, 1)
        )
        + 0.04 / n
    )
    return posterior[1], skip, checked


class TestFailureLogSelective(unittest.TestCase):
    def test_joint_enumeration_of_all_small_observations(self):
        rng = np.random.default_rng(510)
        for n, q in product((2, 4), (0.5, 0.75)):
            z = np.array(list(product((False, True), repeat=n)))
            prior = rng.dirichlet([0.8, 1.5, 0.9], size=z.shape)
            expected = np.array(
                [_reference(a, b, q) for a, b in zip(prior, z, strict=True)]
            )
            actual = s.plan(prior, z, q)
            for i, key in enumerate(("posterior", "skipRisk", "checkRisk")):
                self.assertEqual(actual[key].shape, (len(z),))
                np.testing.assert_allclose(
                    actual[key], expected[:, i], rtol=0, atol=1e-12
                )
            self.assertEqual(actual["pay"].dtype, np.bool_)
            np.testing.assert_array_equal(
                actual["pay"], expected[:, 2] < expected[:, 1]
            )

    def test_uninformative_order_can_still_be_worth_buying(self):
        # Equal prior mass on both past states makes every log marginally fair.
        # Revealing the order can still change which individual check is optimal.
        for n in (2, 4, 8, 16, 32, 64):
            prior = np.broadcast_to([0.5, 0.25, 0.25], (3, n, 3))
            z = np.stack((np.zeros(n, bool), np.ones(n, bool), np.arange(n) % 2 == 0))
            actual = s.plan(prior, z, 0.5)
            np.testing.assert_allclose(actual["posterior"], 0.5, rtol=0, atol=1e-12)
            np.testing.assert_allclose(actual["skipRisk"], 0.1025, rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                actual["checkRisk"], 0.093125 + 0.04 / n, rtol=0, atol=1e-12
            )
            np.testing.assert_array_equal(actual["pay"], np.full(3, n >= 8))

    def test_permuting_items_and_flipping_all_logs(self):
        rng = np.random.default_rng(99)
        prior = rng.dirichlet([1, 2, 1], size=(5, 16))
        z = rng.integers(0, 2, size=prior.shape[:2]).astype(bool)
        indices = rng.permutation(16)
        original = s.plan(prior, z, 0.5)
        permuted = s.plan(prior[:, indices], z[:, indices], 0.5)
        inverted = s.plan(prior, ~z, 0.5)
        for key in ("posterior", "pay", "skipRisk", "checkRisk"):
            np.testing.assert_allclose(permuted[key], original[key], rtol=0, atol=1e-12)
            expected = 1 - original[key] if key == "posterior" else original[key]
            np.testing.assert_allclose(inverted[key], expected, rtol=0, atol=1e-12)

    def test_selective_within_one_batch(self):
        prior = np.broadcast_to([0.5, 0.25, 0.25], (2, 16, 3)).copy()
        prior[1] = [0.9998, 0.0001, 0.0001]
        z = np.ones((2, 16), dtype=bool)
        actual = s.plan(prior, z, 0.5)
        np.testing.assert_array_equal(actual["pay"], [True, False])
        self.assertLess(actual["posterior"][1], 1e-6)
