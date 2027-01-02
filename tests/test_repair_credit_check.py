"""Synthetic independent enumeration of the two operation outcomes."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_credit_check import ceiling, expected


def exhaustive(topic, links, axis, count):
    success = 0.0
    for source, votes in enumerate((count + 1, 7 - count)):
        high = int(links[source]) ^ int(topic)
        for old in product(range(2), repeat=2):
            for new in product(range(2), repeat=2):
                weight = votes / 8 / 4
                for i in range(2):
                    change = 0.5 if i == high else 0.125
                    weight *= change if new[i] != old[i] else 1 - change
                proposed = list(old)
                proposed[axis] = new[axis]
                if tuple(proposed) == new:
                    success += weight
    return success


class RepairCreditCheckTest(unittest.TestCase):
    def setUp(self):
        self.topic = np.array([1, 0, 1])
        self.links = np.array([[1, 1], [1, 0], [0, 0], [0, 1]])
        self.counts = np.array([6, 1, 5, 3, 2, 4, 0], dtype=np.uint8)

    def test_exhaustive_and_batches(self):
        choice = np.random.default_rng(6262).integers(2, size=(2, 3, 3, 4, 7))
        result = expected(self.topic, self.links, choice, self.counts)
        self.assertEqual(result.shape, choice.shape)
        self.assertEqual(result.dtype, np.float64)
        for index in np.ndindex(choice.shape):
            i, j, k = index[-3:]
            ref = exhaustive(
                self.topic[i], self.links[j], choice[index], int(self.counts[k])
            )
            self.assertEqual(result[index], ref)

    def test_counterfactual_links_and_credit_reversal(self):
        action = np.zeros((3, 4, 7), dtype=bool)
        initial = expected(self.topic, self.links, action, self.counts)
        switched = expected(self.topic, self.links[:, ::-1], action, 6 - self.counts)
        np.testing.assert_array_equal(switched, initial)
        np.testing.assert_array_equal(
            expected(self.topic, 1 - self.links, ~action, self.counts), initial
        )
        for source in range(2):
            links = self.links.copy()
            links[:, source] ^= 1
            new = expected(self.topic, links, action, self.counts)
            for k, count in enumerate(self.counts):
                weight = (int(count) + 1, 7 - int(count))[source] / 8
                np.testing.assert_array_equal(
                    abs(new[..., k] - initial[..., k]), 3 / 8 * weight
                )

    def test_perfect_topic_ceiling(self):
        for counts, optimum in (
            ([0, 3, 6], 0.828125),
            ([1, 2, 4, 5], 0.81640625),
            ([3], 0.78125),
        ):
            self.assertEqual(ceiling(counts), optimum)
            action = np.zeros((3, 4, len(counts)), dtype=int)
            a, b = (
                expected(self.topic, self.links, x, counts)
                for x in (action, 1 - action)
            )
            self.assertEqual(np.maximum(a, b).mean(), optimum)
            if counts == [3]:
                np.testing.assert_array_equal(a[:, [1, 3]], b[:, [1, 3]])

    def test_bad_contract(self):
        t, l, c = self.topic, self.links, self.counts
        a = np.zeros((3, 4, 7), dtype=int)
        for invalid in ([-1], [7], [1.0], [], [[1]], True):
            with self.assertRaises(ValueError):
                ceiling(invalid)
            with self.assertRaises(ValueError):
                expected(t, l, a, invalid)
        for args in (
            (t + 1, l, a, c),
            (t[:, None], l, a, c),
            (t, l[:3], a, c),
            (t, l + 1, a, c),
            (t, l, a + 2, c),
            (t, l, a.T, c),
            (t, l, a, c[:3]),
        ):
            with self.assertRaises(ValueError):
                expected(*args)
