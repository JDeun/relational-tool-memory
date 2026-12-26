"""R7655 checks using synthetic votes and all ordered four-event histories."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_memouniform_verify as v


def _allocate(scores, mass, cutoff=None):
    a = np.zeros(len(scores))
    remaining = mass.sum() / 4
    for level in sorted(set(scores), reverse=True):
        if remaining <= 0 or cutoff is not None and level <= cutoff:
            break
        selected = scores == level
        cost = mass[selected].sum()
        a[selected] = min(1, remaining / cost)
        remaining -= min(remaining, cost)
    return a


def _fixture():
    histories = np.array(list(np.ndindex(4, 4, 4, 4)))
    scores = np.array([1, -3, -3, 9])[histories].sum(1)
    mass = np.array([9, 3, 3, 1])[histories].prod(1)
    high = np.array([54, 6, 6, 14])[histories].prod(1)
    low = np.array([42, 18, 18, 2])[histories].prod(1)
    local = _allocate(scores, mass)
    old = _allocate(high / low, low, 1 / 3)
    action = np.column_stack((local, old, np.full(256, 0.25)))
    b = np.arange(21) / 80
    probs = np.array([0.5 + b, 0.25 - b, 0.25 - b, b]).T
    weights = probs[:, histories].prod(-1)
    a = weights @ action
    restore = (
        0.75
        + a[:, None, :] * b[:, None]
        + (1 - a[:, None, :]) * (0.25 - b[:, None]) / 3
    )
    forced = np.zeros((21, 4, 3))
    for flag in range(4):
        rest = histories[histories[:, 1] == flag]
        w = probs[:, rest[:, [0, 2, 3]]].prod(-1)
        averaged = w @ action[histories[:, 1] == flag]
        forced[:, flag] = (
            0.75 + averaged * b[:, None] + (1 - averaged) * (0.25 - b[:, None]) / 3
        )

    vote = np.zeros((2, 64, 8, 4, 17), np.int8)
    for context, (_, lf, rf) in enumerate(np.ndindex(2, 2, 2)):
        for world, (left, right) in enumerate(np.ndindex(2, 2)):
            sign = 1 if lf ^ rf ^ left ^ right == 0 else -1
            vote[0, :, context, world, 0] = sign
            vote[1, :, context, world, 0] = -sign
            vote[:, :32, context, world, 1] = sign
    response = np.full((21, 3, 2, 17), 0.5)
    diagonal = restore[np.arange(21), np.arange(21)]
    response[:, :, 0, 0] = diagonal
    response[:, :, 1, 0] = 1 - diagonal
    response[:, :, :, 1] = 0.5 * diagonal[:, :, None] + 0.25
    return (
        {"vote": vote},
        {"action": action},
        {
            "restore": restore,
            "forced": forced,
            "calls": np.full_like(restore, 1.25),
            "response": response,
        },
    )


class TestMemoUniformVerify(unittest.TestCase):
    def test_expanded_allocation_and_replay(self):
        x, z, y = _fixture()
        fresh = v.verify(x, z, y)
        np.testing.assert_array_equal(fresh["restore"][:, 5], 0.8125)
        np.testing.assert_array_equal(fresh["restore"][5, :, 0], 0.8125)
        np.testing.assert_array_equal(fresh["forced"][:, 1], fresh["forced"][:, 2])
        np.testing.assert_array_equal(fresh["restore"][..., 2], 0.8125)
        np.testing.assert_array_equal(fresh["calls"], 1.25)

    def test_exact_null_and_all_256_histories(self):
        probabilities = (9, 3, 3, 1)
        local = v._table()
        total = Fraction()
        for h in np.ndindex(4, 4, 4, 4):
            a = local[h.count(0), h.count(3)][0]
            numerator = np.prod([probabilities[event] for event in h])
            total += a * Fraction(int(numerator), 16**4)
        self.assertEqual(total, Fraction(1, 4))
        actions = v.decisions()[:, 0].reshape(4, 4, 4, 4)
        for axis in range(4):
            for single in (1, 2):
                for same in (0, 3):
                    self.assertTrue(
                        np.all(actions.take(single, axis) <= actions.take(same, axis))
                    )

    def test_distinguish_recent_and_current(self):
        d = v.recount({"vote": np.zeros((2, 64, 8, 4, 17), np.int8)})
        self.assertTrue(np.all(np.diag(d["restore"][:, :, 0]) >= 0.8125))
        self.assertLess(d["restore"][0, 20, 0], 0.8125)
        self.assertLess(d["restore"][20, 0, 0], 0.8125)
        np.testing.assert_array_equal(d["response"], 0.5)

    def test_reject_changed_policy_or_metric(self):
        x, z, y = _fixture()
        z["action"][42, 1] += 0.001
        with self.assertRaises(AssertionError):
            v.verify(x, z, y)
        z["action"][42, 1] -= 0.001
        for name, value in y.items():
            with self.subTest(name=name), self.assertRaises(AssertionError):
                v.verify(x, z, {**y, name: value + 0.001})

    def test_reject_bad_votes(self):
        x, z, y = _fixture()
        x["vote"][0, 1, 2, 3, 4] = -2
        with self.assertRaises(ValueError):
            v.verify(x, z, y)
