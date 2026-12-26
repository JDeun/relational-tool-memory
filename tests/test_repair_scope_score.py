"""Paired outcome and method selection gates."""

import unittest

import numpy as np
from rtm_repair_scope_audit import decompose
from rtm_repair_scope_score import gates


class TestScopeScore(unittest.TestCase):
    def test_ordered_pairs(self):
        pairs = np.array([[4, 5], [3, 2], [0, 1], [7, 6]])
        result = decompose(np.array([0, 0, 0, 1, 0, 1, 1, 1]), pairs)
        np.testing.assert_array_equal(result, [1, 1, 1, 1])
        np.testing.assert_array_equal(decompose(np.zeros(8), pairs), [0, 0, 4, 0])

    def test_pair_floor(self):
        hits = np.array([[[29, 27, 28, 26, 25]]])
        paired = np.array([[[12, 11, 13, 9, 9]]])
        rates = np.array([[[0.73, 0.72, 0.72, 0.68, 0.72]]])
        local = np.tile(rates[..., None], (1, 1, 1, 6))
        self.assertFalse(gates(hits, paired, rates, local)[1].any())
        paired[0, 0, 0] += 1
        self.assertTrue(gates(hits, paired, rates, local)[2].all())
        local[0, 0, 4, 2] = 0.76
        self.assertTrue(gates(hits, paired, rates, local)[1].all())
        self.assertFalse(gates(hits, paired, rates, local)[2].any())
        rates[0, 0, 2] = 0.731
        self.assertFalse(gates(hits, paired, rates, local)[1].any())
