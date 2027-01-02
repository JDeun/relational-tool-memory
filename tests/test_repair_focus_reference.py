"""Independent R6403 check using the high-risk action identity."""

import unittest
from itertools import product

import numpy as np


def verify(c, z, b, v, w, choice, topic, heads, parts):
    """Integrate each latent rule through its own observed response and channel."""
    kind = np.asarray(c["kind"], dtype=int)
    answer = np.asarray(c["answers"], dtype=int)
    target = np.asarray(z["target"], dtype=int)
    policy = np.asarray(b["policy"], dtype=float).transpose(0, 2, 1)
    lookup = np.asarray(v["index"], dtype=int)
    heads, parts = np.asarray(heads, int), np.asarray(parts, int)
    topic = np.asarray(topic, int)
    choice = np.asarray(choice)
    w = np.asarray(w, dtype=float)
    if not np.isin(choice, [-1, 0, 1]).all() or not np.isin(topic, [0, 1]).all():
        raise ValueError("Invalid choice sign or topic")
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Invalid joint mass")
    total = np.array([w[:, kind == k].sum() for k in range(3)])
    if np.any(total == 0):
        raise ValueError("Missing mechanism class")
    np.testing.assert_allclose(policy.sum(1), 1, rtol=0, atol=1e-12)

    # Count a tie once, a match twice. Each sentence crosses every context.
    match = choice == np.where(topic[:, None] == 0, 1, -1)
    p0 = (2 * match.sum(-2) + (choice == 0).sum(-2)) / (2 * len(topic))
    hit = np.concatenate((p0, 1 - p0), axis=-1)
    n = choice.shape[-1]
    out = np.empty((*choice.shape[:2], len(heads), 6, 3))
    for part in np.unique(parts):
        mass = np.zeros((6, 3, 2 * n))
        for rule, k in enumerate(kind):
            # Each hidden rule supplies exactly one response to each possible
            # action. Encode target orientation in the upper half of the bins.
            offset = n * target[:, rule]
            weight = w[:, rule] / total[k]
            skip = lookup[part, 0] + offset
            mass[0, k] += np.bincount(skip, weight, minlength=2 * n)
            branches = 1 + 2 * np.arange(len(answer)) + answer[:, rule]
            channels = (lookup[part, branches] + offset).ravel()
            for m, rule_policy in enumerate(policy, 1):
                mass[m, k] += np.bincount(
                    channels, (rule_policy * weight).ravel(), minlength=2 * n
                )
        np.testing.assert_allclose(mass.sum(-1), 1, rtol=0, atol=1e-12)
        ids = np.flatnonzero(parts == part)
        out[:, :, ids] = np.einsum("msai,hki->msahk", hit[:, :, heads[ids]], mass)
    pooled = out @ (total / total.sum())
    return 0.4 + 0.4275 * np.concatenate((pooled[..., None], out), axis=-1)


class FocusReferenceTest(unittest.TestCase):
    def test_exhaustive_small_batch(self):
        rng = np.random.default_rng(640301)
        kind = np.array([1, 0, 2, 0, 2, 1])
        answers = rng.integers(2, size=(8, 6))
        target = rng.integers(2, size=(3, 6))
        weights = rng.integers(1, 100, size=(3, 6))
        policy = rng.integers(5, size=(5, 3, 8)).astype(float)
        policy /= policy.sum(-1, keepdims=True)
        index = rng.integers(5, size=(2, 17, 3))
        heads, parts = [1, 0, 1, 2], [0, 1, 1, 0]
        choice = rng.integers(-1, 2, size=(2, 2, 3, 4, 5))
        choice[:, :, 2] = 0
        topic = np.array([0, 1, 1, 0])
        actual = verify(
            {"kind": kind, "answers": answers},
            {"target": target},
            {"policy": policy},
            {"index": index},
            weights,
            choice,
            topic,
            heads,
            parts,
        )
        # Directly enumerate each ticket, context, hidden rule and intervention.
        expected = np.zeros((2, 2, 4, 6, 4))
        for ticket, row, rule, action in product(
            range(4), range(3), range(6), range(-1, 8)
        ):
            high = target[row, rule] ^ topic[ticket]
            chances = np.zeros(6)
            if action < 0:
                branch = 0
                chances[0] = 1
            else:
                branch = 2 * action + 1 + answers[action, rule]
                chances[1:] = policy[:, row, action]
            for arm, head in enumerate(heads):
                channel = index[parts[arm], branch, row]
                sign = choice[:, :, head, ticket, channel]
                reward = np.where(
                    sign == 0, 0.61375, np.where((sign < 0) == high, 0.8275, 0.4)
                )
                contribution = reward[..., None] * chances * weights[row, rule] / 4
                expected[:, :, arm, :, 0] += contribution / weights.sum()
                expected[:, :, arm, :, kind[rule] + 1] += (
                    contribution / weights[:, kind == kind[rule]].sum()
                )
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual[:, :, 3], 0.61375, rtol=0, atol=1e-12)

    def test_opposite_responses(self):
        # Each selected action reveals exactly which of the two channels to use.
        actual = verify(
            {"kind": np.arange(3), "answers": np.array([[0, 1, 1], [1, 0, 0]])},
            {"target": np.array([[0, 1, 1]])},
            {
                "policy": np.array(
                    [[[1, 0]], [[0, 1]], [[0.5, 0.5]], [[1, 0]], [[0, 1]]]
                )
            },
            {"index": np.array([[[2], [0], [1], [0], [1]]])},
            np.ones((1, 3), dtype=int),
            np.array([[[[[1, -1, 0]]]]]),
            [0],
            [0],
            [0],
        )
        expected = [0.61375, 0.8275, 0.4, 0.61375, 0.8275, 0.4]
        np.testing.assert_allclose(actual[0, 0, 0, :, 0], expected, rtol=0, atol=1e-12)
