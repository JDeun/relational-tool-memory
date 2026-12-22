"""Synthetic checks for literal-only relation features."""

import unittest

import numpy as np
from rtm_repair_apimemo_relation import compare, features


class RelationTest(unittest.TestCase):
    def test_unit_vectors_of_fixed_width(self):
        examples = [
            ("()", "None"),
            ("('',)", "''"),
            ("([3, -1], 0.5)", "(True, 2.0)"),
            ("(b'a', {'b': 3}, [], 1j)", "{3, 4}"),
        ]
        matrix = np.stack([features(x, y) for x, y in examples])
        self.assertEqual(matrix.ndim, 2)
        self.assertEqual(matrix.dtype, np.float64)
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-14)

    def test_exchange_and_mixture(self):
        first = ("('cd', 'ef')", "'cd'")
        second = ("('gh', 'ij')", "'ij'")
        query, a, b = "('kl', 'mn')", "'kl'", "'mn'"
        scores = compare(*first, *second, query, a, b)
        self.assertEqual(scores.shape, (3,))
        self.assertEqual(scores.dtype, np.float64)
        self.assertGreater(scores[0], 0)
        self.assertLess(scores[1], 0)
        self.assertEqual(scores[2], scores[:2].mean())
        np.testing.assert_array_equal(compare(*first, *second, query, b, a), -scores)
        np.testing.assert_array_equal(
            compare(*second, *first, query, a, b), scores[[1, 0, 2]]
        )
        np.testing.assert_array_equal(compare(*first, *second, query, a, a), 0)

    def test_transfer_across_values(self):
        for case in (
            ("('ab',)", "'ba'", "('co',)", "'oc'", "('xy',)", "'yx'", "'xy'"),
            ("(2,)", "4", "(5,)", "10", "(8,)", "16", "-16"),
            ("([1, 2],)", "[1]", "([3, 4],)", "[3]", "([5, 6],)", "[5]", "[6]"),
            ("('a',)", "'A'", "('b',)", "'B'", "('c',)", "'C'", "'c'"),
        ):
            with self.subTest(case=case):
                self.assertTrue((compare(*case) > 0).all())

    def test_reject_expressions_and_nonfinite_data(self):
        with self.assertRaises(TypeError):
            features("[1]", "2")
        for x, y in [("(1,)", "str(2)"), ("(1e400,)", "1")]:
            with self.assertRaises(ValueError):
                features(x, y)
