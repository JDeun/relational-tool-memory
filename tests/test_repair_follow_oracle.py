"""Independent 256-outcome oracle for a fifth check on four requests."""

import unittest

import numpy as np


def exact_four(selected, remaining, joint, priority):
    """Average final joint-output success, choosing from first receipts only."""
    selected, remaining, joint, priority = (
        np.asarray(a, dtype=np.float64) for a in (selected, remaining, joint, priority)
    )
    if (
        selected.shape != (4,)
        or remaining.shape != (4,)
        or joint.shape != ()
        or priority.shape != (4, 2)
    ):
        raise ValueError(
            "expected four marginal pairs, one joint rate and two priorities per request"
        )
    for p in (selected, remaining, joint):
        if not np.all((p >= 0) & (p <= 1)):
            raise ValueError("invalid change probability")
    if not np.isfinite(priority).all():
        raise ValueError("nonfinite priority")

    # Code 2*a+b gives the actual change of the inspected operation a
    # and the remaining operation b. Only a is visible to the selector.
    cells = np.column_stack(
        (
            1 - selected - remaining + joint,
            remaining - joint,
            selected - joint,
            np.full(4, joint),
        )
    )
    if (cells < -4 * np.finfo(np.float64).eps).any():
        raise ValueError("joint rate incompatible with marginal probabilities")
    cells = np.maximum(cells, 0.0)
    outcomes = np.indices((4, 4, 4, 4)).reshape(4, -1).T
    probability = cells[np.arange(4), outcomes].prod(axis=1)
    first = outcomes // 2
    other = outcomes % 2
    ranks = priority[np.arange(4), first]
    tied = ranks == ranks.max(axis=1, keepdims=True)
    # Every uninspected change causes a failure unless the fifth check covers it.
    saved = (tied * other).sum(axis=1) / tied.sum(axis=1)
    success = (4 - other.sum(axis=1) + saved) / 4
    return float(probability @ success)


class TestRepairFollowOracle(unittest.TestCase):
    def test_deterministic_and_impossible_observations(self):
        observed = np.array([0, 1, 0, 1])
        ranks = np.array([[0, 9], [9, 0], [1, 9], [9, 0]])
        self.assertEqual(exact_four(observed, [0, 0, 1, 0], 0, ranks), 1)
        self.assertEqual(exact_four(observed, [1, 0, 0, 0], 0, ranks), 0.75)
        self.assertEqual(exact_four([0] * 4, [0] * 4, 0, ranks), 1)
        self.assertEqual(exact_four([1] * 4, [1] * 4, 1, ranks), 0.25)

    def test_ties_uniform_over_highest_requests(self):
        first = np.zeros(4)
        rest = np.array([1, 0, 0.25, 0.75])
        ranks = np.repeat([[3], [3], [1], [2]], 2, axis=1)
        self.assertEqual(exact_four(first, rest, 0, ranks), 0.625)
        ranks[:] = 0
        self.assertAlmostEqual(
            exact_four(first, rest, 0, ranks), 1 - 0.75 * rest.mean()
        )
        # Differing risks on the tied rows detect accidental first-index priority.
        self.assertEqual(exact_four(first, [1, 0, 0, 0], 0, ranks), 13 / 16)

    def test_perfect_positive_and_negative_dependence(self):
        p = np.full(4, 0.5)
        prefer_changed = np.tile([0, 1], (4, 1))
        # A useful check is possible unless all four remaining operations stay unchanged.
        for joint, ranks in ((0.5, prefer_changed), (0.0, 1 - prefer_changed)):
            self.assertEqual(exact_four(p, p, joint, ranks), 0.5 + (15 / 16) / 4)
            self.assertEqual(exact_four(p, p, joint, -ranks), 0.5 + (1 / 16) / 4)

    def test_random_against_conditional_integration(self):
        rng = np.random.default_rng(499)
        for _ in range(40):
            joint = rng.uniform(0.01, 0.8)
            cells = (1 - joint) * rng.dirichlet([1, 1, 1], size=4)
            selected = cells[:, 0] + joint
            remaining = cells[:, 1] + joint
            priority = rng.integers(-2, 3, size=(4, 2))
            expected = 0.0
            for response in np.ndindex(2, 2, 2, 2):
                probability = np.where(response, selected, 1 - selected).prod()
                risk = np.where(
                    response, joint / selected, (remaining - joint) / (1 - selected)
                )
                score = priority[np.arange(4), response]
                alternatives = []
                for index in np.flatnonzero(score == score.max()):
                    unverified = np.delete(risk, index)
                    alternatives.append(1 - unverified.sum() / 4)
                expected += probability * np.mean(alternatives)
            self.assertAlmostEqual(
                exact_four(selected, remaining, joint, priority), expected, places=13
            )

    def test_invalid_inputs_and_roundoff_at_lower_bound(self):
        p = np.full(4, 0.5)
        ranks = np.ones((4, 2))
        self.assertAlmostEqual(
            exact_four(p + 0.3, p + 0.2, 0.5, ranks), 1 - 0.75 * 0.7
        )
        for args in (
            (p[:3], p, 0.1, ranks),
            (p, p, [0.1], ranks),
            (p, p, 0.1, ranks.T),
            (p, p, -0.1, ranks),
            (p, p, 0.51, ranks),
            (p + 0.3, p, 0.29, ranks),
            (p, p + 0.6, 0.5, ranks),
            (p, p, np.nan, ranks),
            (p, p, 0.2, ranks * np.inf),
        ):
            with self.assertRaises(ValueError):
                exact_four(*args)
