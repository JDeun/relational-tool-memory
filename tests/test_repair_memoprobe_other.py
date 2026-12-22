"""R7611. Hand answers and structural checks on the four shared-input families."""

import ast
import unittest
from collections import Counter
from importlib import import_module

from rtm_repair_memopos_feature import paired
from rtm_repair_memoprobe_other import factory

_KEY = (
    ((204, 357), (172, 258), (227, 383)),
    ((255, 306), (258, 215), (249, 206)),
    ((255, 357), (215, 301), (254, 295)),
    ((408, 306), (344, 301), (416, 359)),
    ((26, 24), (50, 45), (88, 79)),
    ((24, 27), (44, 50), (81, 92)),
    ((35, 39), (67, 75), (83, 93)),
    ((40, 35), (75, 66), (97, 86)),
    (("5tone", "5t0n3"), ("5hine", "5h1n3"), ("noi5e", "n0153")),
    (("5ton3", "5t0ne"), ("5hin3", "5h1ne"), ("5pic3", "5p1ce")),
    (("5tone", "5t0n3"), ("5h1ne", "5hin3"), ("5pore", "5p0r3")),
    (("5ton3", "5t0ne"), ("5h1n3", "5hine"), ("513v3", "5ieve")),
    (((2, 2), (8, 8)), ((5, 4), (5, 6)), ((1, 3), (9, 7))),
    (((8, 2), (2, 8)), ((6, 5), (4, 5)), ((4, 3), (6, 7))),
    (((8, 2), (2, 8)), ((5, 4), (5, 6)), ((2, 6), (8, 4))),
    (((2, 2), (8, 8)), ((4, 5), (6, 5)), ((7, 7), (3, 3))),
)


class MemoProbeOther(unittest.TestCase):
    def test_hand_answers(self):
        self.assertIsInstance(factory(), tuple)
        self.assertEqual(len(factory()), 16)
        for item, key in zip(factory(), _KEY, strict=True):
            names, functions, *inputs = item
            with self.subTest(pair=names):
                self.assertEqual(len(names), 2)
                self.assertEqual(len(functions), 2)
                self.assertEqual(len(set(map(repr, inputs))), 3)
                self.assertEqual(len({repr(a) for row in key for a in row}), 6)
                for args, expected in zip(inputs, key, strict=True):
                    self.assertIs(type(args), tuple)
                    self.assertEqual(
                        tuple(repr(fn(*args)) for fn in functions),
                        tuple(map(repr, expected)),
                    )

    def test_shared_calls_distinguish_all_eight_functions(self):
        items = factory()
        for first in range(0, 16, 4):
            group = items[first : first + 4]
            self.assertEqual(len({row[2:4] for row in group}), 1)
            past, probe = group[0][2:4]
            functions = [fn for row in group for fn in row[1]]
            self.assertEqual(
                len({tuple(map(type, args)) for row in group for args in row[2:]}), 1
            )
            self.assertEqual(
                len(
                    {
                        type(fn(*args))
                        for row in group
                        for args in row[2:]
                        for fn in functions
                    }
                ),
                1,
            )
            records = [(fn(*past), fn(*probe)) for fn in functions]
            self.assertEqual(len(set(records)), 8)
            for observed in zip(*records, strict=True):
                counts = Counter(observed)
                self.assertGreaterEqual(sum(freq >= 2 for freq in counts.values()), 2)
                self.assertLessEqual(max(counts.values()), 4)
            history = {v for pair in records for v in pair}
            new = [fn(*row[4]) for row in group for fn in row[1]]
            self.assertEqual(len(set(new)), 8)
            self.assertTrue(history.isdisjoint(new))

    def test_width_and_distinct_candidates(self):
        for names, functions, *inputs in factory():
            self.assertTrue(
                all(name and name.isascii() and name.isprintable() for name in names)
            )
            for args in inputs:
                with self.subTest(names=names, args=args):
                    x = repr(args)
                    a, b = (repr(fn(*args)) for fn in functions)
                    self.assertNotEqual(a, b)
                    self.assertEqual(len(a), len(b))
                    self.assertLessEqual(len(a), 18)
                    self.assertLessEqual(len(x), 28)
                    for literal in (x, a, b):
                        self.assertEqual(repr(ast.literal_eval(literal)), literal)
                        self.assertTrue(literal.isascii() and literal.isprintable())
                    for left, right in zip(paired(x, a), paired(x, b), strict=True):
                        self.assertTrue((left != right).any())
                        for vector in (left, right):
                            self.assertAlmostEqual(float(vector @ vector), 1.0)

    def test_different_from_eleven_previous_panels(self):
        def canonical(args):
            return tuple(sorted(map(repr, args)))

        items = factory()
        names = {name for row in items for name in row[0]}
        inputs = {canonical(args) for row in items for args in row[2:]}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(inputs), 24)
        outcomes = {
            frozenset(repr(value) for row in key for value in row) for key in _KEY
        }
        for prefix in (
            "apimemo_numeric",
            "apimemo_text",
            "memolearn_numeric",
            "memolearn_text",
            "memobind_numeric",
            "memobind_text",
            "memopos_sequence",
            "memopos_control",
            "memobranch_order",
            "memobranch_other",
            "memofrozen_order",
            "memofrozen_other",
            "memofeedback_order",
            "memofeedback_other",
            "memocenter_order",
            "memocenter_other",
            "memoselect_order",
            "memoselect_other",
            "memosigned_order",
            "memosigned_other",
            "memofit_order",
            "memofit_other",
        ):
            with self.subTest(module=prefix):
                others = import_module("rtm_repair_" + prefix).entries()
                self.assertFalse(
                    names.intersection(label for item in others for label in item[:2])
                )
                self.assertFalse(
                    inputs.intersection(
                        canonical(ast.literal_eval(row[0]))
                        for item in others
                        for row in item[2:]
                    )
                )
                self.assertFalse(
                    outcomes.intersection(
                        frozenset(v for row in item[2:] for v in row[1:])
                        for item in others
                    )
                )
