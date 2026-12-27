import unittest
from itertools import permutations, product

import rtm_repair_memodaydory_barnacle as b


class Pairings(unittest.TestCase):
    def test_swap(self):
        row = (-1, 1, -1, 1, -1, -1)
        fixed = b.swap(row, 0)
        self.assertEqual((b.total(row), b.total(fixed)), (-1, 3))
        self.assertEqual(b.swap(fixed, 0), row)
        with self.assertRaises(ValueError):
            b.swap(row, 2)
        with self.assertRaises(ValueError):
            b.replace(row, 2, 0)

    def test_inverse(self):
        for row in product((-1, 1), repeat=4):
            self.assertEqual(b.inverse(row), row)
        row = (1, -1, 1, -1)
        reverse = tuple(-v for v in row)
        self.assertEqual(b.structural(row), b.structural(reverse))
        self.assertNotEqual(
            b.total(b.replace(row, 0, 1)), b.total(b.replace(reverse, 0, 1))
        )

    def test_small_permutation_columns(self):
        rows = tuple(product((-1, 1), repeat=6))
        signatures = [
            tuple(
                sum(row[i] * row[3 + p[i]] for i in range(3))
                for p in permutations(range(3))
            )
            for row in rows
        ]
        labels, orders = b.exhaustive(rows, 3)
        self.assertEqual(orders, 6)
        self.assertEqual(labels, b.labels(signatures))
        self.assertEqual(labels, b.refine(rows, False)[0])

    def test_counts(self):
        count, sizes = b.formula(3)
        self.assertEqual(count, 22)
        self.assertEqual(sizes, {2: 20, 12: 2})
        self.assertEqual(sum(size * amount for size, amount in sizes.items()), 64)

    def test_equality_of_marginals(self):
        toy = b.analyze(3)
        self.assertEqual(toy["permutation"], {"states": 22, "bits": 5})
        self.assertEqual(toy["with_replacement"], {"states": 64, "bits": 6})
        self.assertEqual(toy["combined_depth"], [4, 64])
        for case in ("same_A", "same_products"):
            left, right = toy[case]["histories"]
            self.assertNotEqual(left["after"], right["after"])
            self.assertEqual(sum(left["B"]), sum(right["B"]))
            self.assertEqual(sum(left["A"]), sum(right["A"]))
            for hist in (left, right):
                row = hist["A"] + hist["B"]
                self.assertEqual(b.total(row), toy[case]["initial"])
                self.assertEqual(b.total(b.swap(row, 0)), hist["after"])

    def test_ambiguous_fixed_columns(self):
        left = (1, 1, 1, -1, -1, 1)
        right = (-1, 1, 1, -1, -1, -1)
        self.assertEqual(b.structural(left), b.structural(right))
        self.assertEqual(b.total(left), b.total(right))
