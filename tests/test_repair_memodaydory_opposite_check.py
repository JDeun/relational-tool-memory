"""Hand-computed score changes and strict-boundary cases for the parity audit."""

import unittest

import numpy as np
from rtm_repair_memodaydory_opposite_check import verify


def examples():
    scores = np.array(
        [
            [[-2, -5], [2, -5], [-2, -5]],
            [[0, 0], [1, 1], [-1, -1]],
            [[1, 1], [0, 0], [0, 0]],
            [[0, 0], [1, -1], [-1, 1]],
        ],
        dtype=np.float32,
    )
    parts = np.array(
        [[1, 1, 1, 1], [0, 1, 0, 0], [0, 0, 0, -1], [1, 0, 0, 0]], np.float64
    )
    votes = np.zeros((4, 16, 2), np.bool_)
    for k in range(16):
        votes[0, k, 0] = k.bit_count() >= 3
        votes[1, k] = bool(k & 2)
        votes[2, k] = not (k & 8)
        votes[3, k, 0] = bool(k & 1)
    reachable = np.array([[True, True], [False, True], [False, False], [True, True]])
    yes = np.array([[True, False]] * 4)
    units = np.zeros((4, 4, 2), np.int64)
    # In the first pair each component is pivotal when third (six orders).
    units[0, :, 0] = 6
    units[1, 1] = [24, -24]
    units[2, 3] = [-24, 24]
    units[3, 0] = [24, 0]
    return [scores, parts, votes, reachable, yes, units]


class ParityCheck(unittest.TestCase):
    def test_known_changes_and_ties(self):
        data = examples()
        self.assertIs(verify(*data), True)
        data[4] = ~data[4]
        data[5] = -data[5]
        self.assertIs(verify(*data), True)

    def test_extreme_cancellation_and_subnormal(self):
        big = float(np.finfo(np.float32).max)
        tiny = float(np.finfo(np.float32).smallest_subnormal)
        scores = np.array(
            [[[-big, 0], [tiny, 0], [-big, 0]], [[0, 0], [tiny, 0], [0, 0]]],
            dtype=np.float32,
        )
        # All four exact coefficients in the first row are (big + tiny) / 4.
        # Rounding them first would incorrectly turn the final vote into a tie.
        parts = np.array([[big / 4] * 4, [tiny / 4] * 4], np.float64)
        votes = np.zeros((2, 16, 2), np.bool_)
        votes[0, 15, 0] = True
        votes[1, 1:, 0] = True
        votes[:, [2, 8, 10, 11, 14], 1] = True
        yes = reachable = np.ones((2, 2), np.bool_)
        # For source B each common term wins when added to a tie (six
        # empty-prefix orders and four orders with two cancelling terms).
        units = np.array([[[6, -10], [6, 10], [6, -10], [6, 10]]] * 2, np.int64)
        self.assertTrue(verify(scores, parts, votes, reachable, yes, units))
        votes[0, 15, 0] = False
        with self.assertRaisesRegex(ValueError, "votes"):
            verify(scores, parts, votes, reachable, yes, units)

    def test_changed_values(self):
        for index in range(6):
            data = examples()
            a = data[index]
            if a.dtype == np.bool_:
                a.flat[0] = not a.flat[0]
            elif index == 1:
                a.flat[0] = np.nextafter(1.0, 2.0)
            else:
                a.flat[0] += 1
            with self.subTest(index=index), self.assertRaises(ValueError):
                verify(*data)
        # Conserving the total per source does not validate the attribution.
        data = examples()
        data[5][0, :2, 0] = [5, 7]
        with self.assertRaisesRegex(ValueError, "units"):
            verify(*data)

    def test_malformed(self):
        for i, arr in enumerate(examples()):
            for bad in (None, arr[:-1], arr.tolist(), arr.astype(np.int32)):
                data = examples()
                data[i] = bad
                with self.subTest(i=i), self.assertRaises(ValueError):
                    verify(*data)
        with self.assertRaises(ValueError):
            verify(*(a[:0] for a in examples()))
        for i in (0, 1):
            for value in (np.nan, np.inf, -np.inf):
                data = examples()
                data[i].flat[0] = value
                with self.assertRaises(ValueError):
                    verify(*data)
