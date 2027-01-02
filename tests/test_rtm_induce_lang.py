import unittest
from itertools import product

from rtm_induce_lang import OPS, enumerate_all, extend, program, step


class ListLanguageTests(unittest.TestCase):
    def test_all_operations(self):
        x, z = (2, 0, -4, 3), (8, -3, 5)
        expected = {
            "reverse": (3, -4, 0, 2),
            "sort": (-4, 0, 2, 3),
            "even": (2, 0, -4),
            "positive": (2, 3),
            "negate": (-2, 0, 4, -3),
            "increment": (3, 1, -3, 4),
            "double": (4, 0, -8, 6),
            "prefix": (2, 2, -2, 1),
            "drop": (0, -4, 3),
            "add": (10, -3, 1),
            "sub": (-6, 3, -9),
            "max": (8, 0, 5),
        }
        self.assertEqual(OPS, tuple(expected))
        for op, name in enumerate(OPS):
            with self.subTest(name=name):
                self.assertEqual(step(op, x, z), expected[name])
                self.assertEqual(step(op, (), z), ())
        self.assertEqual(step(10, (1,), z), (-7,))
        self.assertEqual(step(11, x, ()), ())

    def test_fixed_second_operand(self):
        rows = (((3, 4, 5), (1, 8)), ((1, 2), (6, 7, 0)))
        code = (8, 9, 10)
        outputs = ((4, 5), (2,))
        self.assertEqual(tuple(program(code, row) for row in rows), outputs)
        current = tuple(row[0] for row in rows)
        for op in code:
            current = extend(op, current, rows)
        self.assertEqual(current, outputs)

    def test_shortest_ties_and_depth(self):
        rows = (((2, 1), (0, 0)),)
        self.assertEqual(enumerate_all(rows, 0), {((2, 1),): ()})
        depth_one = enumerate_all(rows, 1)
        self.assertEqual(depth_one[((1, 2),)], (0,))
        self.assertEqual(depth_one[((2, 1),)], ())
        self.assertNotIn(((4, 3),), depth_one)
        self.assertIn(((4, 3),), enumerate_all(rows, 2))
        self.assertEqual(enumerate_all(()), {(): ()})

    def test_pruning_matches_every_program(self):
        rows = (((1, -2, 3), (0, 3)), ((2, 0), (5, 1, -1)), ((), ()))
        oracle = {}
        for n in range(4):
            for code in product(range(12), repeat=n):
                signature = tuple(program(code, row) for row in rows)
                oracle.setdefault(signature, code)
        self.assertEqual(list(enumerate_all(rows).items()), list(oracle.items()))

    def test_reject_invalid_input(self):
        for op in (-1, len(OPS)):
            with self.assertRaises(ValueError):
                step(op, (), ())
        with self.assertRaises(ValueError):
            extend(0, ((1,),), ())
        with self.assertRaises(ValueError):
            enumerate_all((), -1)
