import unittest
from fractions import Fraction

import rtm_repair_memodaydory_bonito as b


class BonitoTest(unittest.TestCase):
    def test_negative_answer_changes_orientation_before_tie_break(self):
        first = (-1, 1, 1)
        self.assertEqual(b.align(first, -1, first), (-1, -1, -1))
        aligned = b.align(first, -1, (1, 1, 1))
        self.assertEqual(aligned, (1, -1, -1))
        self.assertEqual(b.direct((3, 1, 2), aligned), 1)
        self.assertEqual(b.direct((3, 1, 2), (-1, 1, 1)), 1)

    def test_strict_boundary_and_zero(self):
        cases = [
            ((2, 3, 4), ("majority",)),
            ((1, 3, 5), ("coordinate", 2)),
            ((1, 2, 3), ("boundary", 2)),
            ((1, 1, 0), ("either", 0, 1)),
            ((0, 3, 0), ("coordinate", 1)),
        ]
        for mass, rule in cases:
            with self.subTest(mass=mass):
                self.assertEqual(b.classify(mass), rule)
                self.assertEqual(
                    b.table(mass), tuple(b.decision(rule, q) for q in b.QUERIES)
                )
        for mass in ((0, 0, 0), (-1, 2, 3), (2, 3)):
            with self.assertRaises(ValueError):
                b.classify(mass)

    def test_update_separates_previously_equivalent_states(self):
        left, right = (2, 2, 2), (5, 5, 8)
        self.assertEqual(b.table(left), b.table(right))
        self.assertNotEqual(b.signature(left), b.signature(right))
        for m, answer in [(left, -1), (right, 1)]:
            exact = (Fraction(m[0], 2), *m[1:])
            self.assertEqual(b.direct(exact, (-1, -1, 1)), answer)
            self.assertEqual(b.table(exact), b.table(b.halve(m, 0)))

    def test_nonnegative_primitive_intersection(self):
        a, d = (1, -1, -1), (0, 1, -1)
        self.assertEqual(b.ray(a, d), (2, 1, 1))
        self.assertEqual(b.ray(d, a), (2, 1, 1))
        self.assertEqual(b.ray((1, 0, 0), (0, 1, 0)), (0, 0, 1))
        self.assertIsNone(b.ray(a, a))
        self.assertIsNone(b.ray((1, 1, 0), (0, 0, 1)))

    def test_small_grid_and_orientation(self):
        rows, stats = b.grid(1, 2)
        self.assertEqual(stats["triples"], 8)
        self.assertEqual(stats["capacity"]["aligned"], {"states": 4, "bits": 2})
        self.assertIn(b.signature((2, 1, 1)), rows)
        self.assertEqual(len(b.unaligned([b.table((7, 1, 1))])), 2)
        self.assertEqual(len(b.unaligned([b.table((1, 1, 1))])), 8)


if __name__ == "__main__":
    unittest.main()
