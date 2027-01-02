"""Check that the restricted repair bound is sharp and policy dependent."""

import unittest

import numpy as np
from rtm_repair_memodayceiling_policy import apply, freeze
from rtm_repair_memodayceiling_score import panel


class CeilingTest(unittest.TestCase):
    def test_perfect_repairs_only_on_nonunanimous_notices(self):
        ids = np.random.default_rng(8).permutation(256)
        correct = (ids // 2 % 2) ^ (ids % 2)
        source = correct.copy()
        source[ids < 2] ^= 1
        tables = np.indices((8, 8), dtype=np.uint8)[source]
        tables[ids == 1, 6, 7] = 5
        f = freeze(tables, correct)
        pairs = np.array([[0, 1], [2, 3]])
        pred = apply(tables, f["sources"], pairs)
        result = panel(np.stack([pred, pred]), pairs, ids, np.stack([f["fixed"]] * 2))
        np.testing.assert_array_equal(result["fixedWrong"], [1, 1])
        np.testing.assert_array_equal(result["fixedErrors"], [2, 2])
        np.testing.assert_array_equal(result["share"], 0.5)
        np.testing.assert_array_equal(result["hits"][0, 0], [508, 508, 510, 512, 510])
        np.testing.assert_array_equal(result["hits"][0, 1], [252, 252, 254, 256, 254])
        np.testing.assert_array_equal(result["required"][0], [13, 8])

    def test_all_mutable_and_no_numeric_dependency(self):
        tables = np.zeros((256, 8, 8), np.uint8)
        f = freeze(tables, np.ones(256, np.uint8))
        self.assertFalse(f["fixed"].any())
        np.testing.assert_array_equal(f["sources"][0], 0)
        np.testing.assert_array_equal(f["sources"][1], 1)
        with self.assertRaises(ValueError):
            apply(tables, f["sources"], np.array([[4, 4]]))
        with self.assertRaises(ValueError):
            freeze(tables, np.full(256, -1))
