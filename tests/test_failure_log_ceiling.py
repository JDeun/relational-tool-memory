"""R5807. Integrate over all ordered histories and both noisy log meanings."""

import unittest

import numpy as np
from test_regex_alert_ceiling import _joint

HELD = tuple(
    (weight, alpha, cut)
    for alpha in (0.18, 1.7)
    for cut, weight in ((0, 0.25), (3, 0.125), (9, 0.125))
)
TRUTH = np.array(((0, 0), (1, 0), (1, 1)))


def _policy(joint):
    """Return an action and its unconditional contribution for each history."""
    mass = joint.sum(axis=1)
    costs = np.zeros_like(joint, dtype=float)
    for action in range(3):
        if action:
            costs[:, action] += 0.04 * mass
        for actual, targets in enumerate(TRUTH):
            compatible = np.ones(3, dtype=bool)
            if action:
                compatible = TRUTH[:, action - 1] == targets[action - 1]
            evidence = joint[:, compatible]
            denominator = evidence.sum(axis=1, keepdims=True)
            prediction = np.divide(
                evidence @ TRUTH[compatible],
                denominator,
                out=np.zeros((len(mass), 2)),
                where=denominator > 0,
            )
            squared = ((prediction - targets) ** 2).mean(axis=1)
            costs[:, action] += joint[:, actual] * squared
    # Apply the tolerance to conditional loss, before weighting by history mass.
    conditional = costs / mass[:, None]
    chosen = (conditional <= conditional.min(axis=1, keepdims=True) + 1e-12).argmax(
        axis=1
    )
    return chosen, costs[np.arange(len(mass)), chosen]


def _with_log(joint, flip):
    parts = []
    for meaning in (0, 1):
        likelihood = np.where(TRUTH[:, 0] == meaning, 1 - flip, flip)
        parts.append(joint * likelihood)
    np.testing.assert_allclose(parts[0] + parts[1], joint, rtol=1e-14, atol=0)
    (a, left), (b, right) = map(_policy, parts)
    return left + right, a != b


def reference():
    totals = np.zeros(4)
    marginal = np.zeros(3)
    for start in range(0, 3**12, 3**9):
        ids = np.arange(start, start + 3**9)
        history = np.stack(np.unravel_index(ids, (3,) * 12), axis=1)
        joint = _joint(history, HELD)
        marginal += joint.sum(axis=0)
        _, blind = _policy(joint)
        informed, changed = _with_log(joint, 0.25)
        null, independent_change = _with_log(joint, 0.5)
        np.testing.assert_allclose(null, blind, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(independent_change, False)
        totals += [blind.sum(), informed.sum(), joint[changed].sum(), null.sum()]
    np.testing.assert_allclose(marginal, 1 / 3, rtol=0, atol=1e-12)
    blind, informed, flips, null = map(float, totals)
    return {
        "blind": blind,
        "informed": informed,
        "gain": blind - informed,
        "policyFlips": flips,
        "nullGain": blind - null,
    }


class FailureLogCeiling(unittest.TestCase):
    def test_population_bounds(self):
        import rtm_failure_log_ceiling as model

        expected = reference()
        metadata, _ = model.bounds()
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertAlmostEqual(metadata[key], value, delta=1e-12)
        self.assertLessEqual(abs(expected["nullGain"]), 1e-12)

    def test_conditional_ties_and_rare_histories(self):
        # Symmetric uncertainty prefers the past check on ties at every mass.
        joint = np.array([[1.0, 1, 1], [1, 1, 1], [1, 0, 0], [0, 1, 1]])
        joint[1] *= 1e-15
        action, cost = _policy(joint)
        np.testing.assert_array_equal(action, [1, 1, 0, 2])
        np.testing.assert_allclose(
            cost / joint.sum(axis=1),
            [0.04 + 1 / 12, 0.04 + 1 / 12, 0, 0.04],
            rtol=0,
            atol=1e-14,
        )


if __name__ == "__main__":
    print(reference())
