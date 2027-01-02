"""Synthetic controls for unbounded opposite score shifts."""

import unittest

import numpy as np
import rtm_repair_memodaydory_opposite as op
from rtm_repair_memodaydory_opposite_check import verify


class OppositeSigns(unittest.TestCase):
    def test_order_and_forward_reverse(self):
        scores = np.array(
            [[[0, 0], [10, 2], [4, 0]], [[1, -1], [2, -2], [0, 0]]], np.float32
        )
        parts, votes, possible = op.decompose(scores)
        np.testing.assert_array_equal(parts, [[1, 2, 3, 4], [1, 0, 0, 0]])
        np.testing.assert_array_equal(possible, [[False, True], [True, True]])
        np.testing.assert_array_equal(votes[:, 1], [[True, False], [True, False]])
        yes = np.array([[True, True], [True, False]])
        units = op.credit(scores, yes)
        self.assertTrue(verify(scores, parts, votes, possible, yes, units))
        np.testing.assert_array_equal(units.sum(1), [[24, 24], [0, 0]])
        reverse, _, inverse = op.decompose(scores[:, [0, 2, 1]])
        np.testing.assert_array_equal(reverse, parts * [-1, -1, 1, 1])
        np.testing.assert_array_equal(inverse, possible[:, ::-1])

    def test_boundary_and_cancellation(self):
        a = np.finfo(np.float32).max
        tiny = np.finfo(np.float32).smallest_subnormal
        scores = np.array(
            [[[a, -a], [0, 0], [tiny, tiny]], [[tiny, 0], [0, tiny], [a, a]]],
            np.float32,
        )
        parts, votes, possible = op.decompose(scores)
        pred = op.summary(scores, parts, votes, possible)
        self.assertEqual(pred["impossible"], [0, 1])
        self.assertEqual(pred["commonShift"], 0)
        self.assertEqual(pred["contrastShift"], 2)
        yes = np.array([[False, False], [False, True]])
        self.assertTrue(
            verify(scores, parts, votes, possible, yes, op.credit(scores, yes))
        )
        np.testing.assert_array_equal(votes[:, 15], yes)

    def test_reject_bad_data(self):
        for scores in (
            np.ones((3, 3, 2)),
            np.ones((1, 3, 3), np.float32),
            np.full((2, 3, 2), np.inf, np.float32),
        ):
            with self.assertRaises(ValueError):
                op.decompose(scores)
        with self.assertRaises(ValueError):
            op.credit(np.ones((2, 3, 2), np.float32), np.ones((2, 2)))
