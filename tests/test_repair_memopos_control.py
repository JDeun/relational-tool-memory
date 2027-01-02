"""Manual control answers and cross-panel checks for R7488."""

import ast
import unittest

import rtm_repair_apimemo_numeric as memo_number
import rtm_repair_apimemo_text as memo_text
import rtm_repair_memobind_numeric as bind_number
import rtm_repair_memobind_text as bind_text
import rtm_repair_memolearn_numeric as learn_number
import rtm_repair_memolearn_text as learn_text
from rtm_repair_apimemo_data import panel
from rtm_repair_memopos_control import entries

_KEY = (
    (
        ((3, 4, 6), 72, 108),
        ((5, 2, 7), 70, 118),
        ((4, 3, 8), 96, 136),
    ),
    (
        ((50,), 122.0, 10.0),
        ((95,), 203.0, 35.0),
        ((-85,), -121.0, -65.0),
    ),
    (
        ((200, 15), 170, 230),
        ((350, 20), 280, 420),
        ((480, 25), 360, 600),
    ),
    (
        (([7, -4, 6, -5],), 13, -9),
        (([8, -3, -7],), 8, -10),
        (([-6, 1, -2, 4],), 5, -8),
    ),
    (
        (([4, 16],), 6.4, 8.0),
        (([2, 18],), 3.6, 6.0),
        (([7, 14, 28],), 12.0, 14.0),
    ),
    (
        ((1 + 1j,), 1 - 1j, 0.5 - 0.5j),
        ((-2 + 2j,), -2 - 2j, -0.25 - 0.25j),
        ((4 - 4j,), 4 + 4j, 0.125 + 0.125j),
    ),
    (
        ((16, 40), (2, 5), (3, 5)),
        ((15, 35), (3, 7), (4, 7)),
        ((21, 56), (3, 8), (5, 8)),
    ),
    (
        (({4: 9, 7: 6},), 78, 15),
        (({6: 11, 9: 8},), 138, 19),
        (({3: 14, 8: 9},), 114, 23),
    ),
    (
        (({"ink": "sky blue"},), "ink=sky+blue", 'ink="sky blue"'),
        (({"id": "a+b"},), "id=a%2Bb", 'id="a+b"'),
        (({"tag": "x/y"},), "tag=x%2Fy", 'tag="x/y"'),
    ),
    (
        (("0.125",), "12.5%", "1.25e-01"),
        (("2.75",), "275.0%", "2.75e+00"),
        (("0.035",), "3.5%", "3.50e-02"),
    ),
    (
        (("%",), "PERCENT SIGN", "Po"),
        (("+",), "PLUS SIGN", "Sm"),
        (("4",), "DIGIT FOUR", "Nd"),
    ),
    (
        (("mask",), 1, 3),
        (("jacket",), 2, 4),
        (("rhythms",), 0, 7),
    ),
    (
        (("red, fox!",), "red fox", "red,fox!"),
        (("hi: all.",), "hi all", "hi:all."),
        (("oak + ash",), "oak  ash", "oak+ash"),
    ),
    (
        (("note",), "*note*", "<em>note</em>"),
        (("key",), "*key*", "<em>key</em>"),
        (("aside",), "*aside*", "<em>aside</em>"),
    ),
    (
        (("31",), 25, 49),
        (("53",), 43, 83),
        (("104",), 68, 260),
    ),
    (
        (("03:45",), 225, 1215),
        (("11:20",), 680, 760),
        (("17:30",), 1050, 390),
    ),
)


class MemoPosControl(unittest.TestCase):
    def test_handwritten_answers(self):
        for (a, b, *rows), key in zip(entries(), _KEY, strict=True):
            for row, expected in zip(rows, key, strict=True):
                with self.subTest(operations=(a, b), args=expected[0]):
                    self.assertEqual(row, tuple(map(repr, expected)))
                    parsed = tuple(map(ast.literal_eval, row))
                    self.assertEqual(parsed, expected)
                    self.assertIs(type(parsed[1]), type(parsed[2]))

    def test_contract(self):
        items = entries()
        self.assertIsInstance(items, tuple)
        self.assertEqual(len(items), 16)
        self.assertEqual(items, entries())
        # Exercise the actual panel validation without loading any captures.
        data = panel(memo_number.entries() + items, None)
        self.assertEqual(data["runs"].shape, (32, 3, 3))
        for item in items:
            self.assertIsInstance(item, tuple)
            self.assertEqual(len(item), 5)
            for name in item[:2]:
                self.assertTrue(name and name.isascii() and name.isprintable())
            outputs = [s for row in item[2:] for s in row[1:]]
            self.assertEqual(len(set(outputs)), 6)
            self.assertEqual(len({type(ast.literal_eval(s)) for s in outputs}), 1)
            for x, a, b in item[2:]:
                self.assertIsInstance(ast.literal_eval(x), tuple)
                self.assertTrue(len(x) <= 28 and max(len(a), len(b)) <= 18)
                self.assertTrue(all(s.isascii() and s.isprintable() for s in (x, a, b)))

    def test_distinct_inputs_and_names(self):
        items = entries()
        names = {name for item in items for name in item[:2]}
        inputs = {row[0] for item in items for row in item[2:]}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(inputs), 48)
        self.assertEqual(
            len({v for item in items for row in item[2:] for v in row[1:]}), 96
        )
        for source in (
            memo_number,
            memo_text,
            learn_number,
            learn_text,
            bind_number,
            bind_text,
        ):
            with self.subTest(source=source.__name__):
                previous = source.entries()
                self.assertTrue(
                    names.isdisjoint(name for item in previous for name in item[:2])
                )
                self.assertTrue(
                    inputs.isdisjoint(row[0] for item in previous for row in item[2:])
                )


if __name__ == "__main__":
    unittest.main()
