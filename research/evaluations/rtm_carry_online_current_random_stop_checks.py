"""Exact shared-draw checks for R2294."""

import itertools
import unittest

import numpy as np
import rtm_carry_online_current_random_stop as t


class Lottery(unittest.TestCase):
    def test_enumeration(self):
        a = np.array([0.25, 0.5, 0.75])
        b = np.array([0.75, 0.5, 0.25])
        counts = np.zeros((4, 4))
        for draw in itertools.product((0.125, 0.375, 0.625, 0.875), repeat=3):
            choices = [next((j for j in range(3) if draw[j] < h[j]), 3) for h in (a, b)]
            counts[tuple(choices)] += 1 / 64
        np.testing.assert_array_equal(t.mass(a), counts.sum(1))
        np.testing.assert_array_equal(t.mass(b), counts.sum(0))
        self.assertEqual(t.disagreement(a, b), 1 - counts.trace())
        self.assertEqual(t.disagreement(a, a), 0)

    def test_forced(self):
        p = np.array([[1.0, 0, 0], [0, 0, 0], [0, 1, 0]])
        np.testing.assert_array_equal(t.mass(p), np.eye(4)[[0, 3, 1]])
        np.testing.assert_array_equal(t.disagreement(p, p[[0, 2, 1]]), [0, 1, 1])
        with self.assertRaises(AssertionError):
            t.mass(np.array([0.3, 1.1, 0.4]))
