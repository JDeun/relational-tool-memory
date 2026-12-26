"""Exhaustive small tests for the final-write bound."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_scope_limit import bound
from rtm_repair_scope_limit_check import paired
from rtm_repair_stream_check import expected


class TestActionLimit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(671)
        self.choices = rng.integers(2, size=(2, 4, 4, 64))
        self.links = np.array([[1, 0], [1, 1], [0, 0], [0, 1]])
        self.law = rng.random((3, 64, 2))
        self.law /= self.law.sum((1, 2), keepdims=True)
        self.pairs = np.array([[2, 0], [1, 3]])

    def test_all_possible_keys(self):
        q = bound(*self.choices, self.links, self.law)
        scores = []
        paired_scores = []
        for key in product((0, 1), repeat=4):
            t = np.array(key)
            vals = expected(t, self.links, self.choices, self.law).mean((1, 2, 3))
            gap = vals[0] - vals[1]
            self.assertAlmostEqual(gap, np.mean(q["zero"] * (1 - 2 * t)))
            scores.append(gap)
            if (t[self.pairs].sum(1) == 1).all():
                paired_scores.append(gap)
        self.assertAlmostEqual(max(scores), q["ceiling"])
        self.assertAlmostEqual(max(paired_scores), paired(q["zero"], self.pairs))
        self.assertLessEqual(q["ceiling"], q["loose"])

    def test_identical_actions(self):
        q = bound(self.choices[0], self.choices[0], self.links, self.law)
        self.assertEqual(q["ceiling"], 0)
        self.assertEqual(q["loose"], 0)

    def test_degenerate_inputs(self):
        self.law *= 2
        with self.assertRaises(ValueError):
            bound(*self.choices, self.links, self.law)
        with self.assertRaises(ValueError):
            paired(np.ones(4), np.array([[0, 1], [1, 2]]))
