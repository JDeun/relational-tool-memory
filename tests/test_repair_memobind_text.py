"""Manual key and cross-panel constraints for held-out string operations."""

import ast
import unittest

import rtm_repair_apimemo_numeric as memo_numbers
import rtm_repair_apimemo_text as memo_text
import rtm_repair_memolearn_numeric as learn_numbers
import rtm_repair_memolearn_text as learn_text
from rtm_repair_apimemo_data import panel
from rtm_repair_memobind_text import entries

_EXPECTED = (
    (
        (("agenda", "a"), 0, 5),
        (("civic", "i"), 1, 3),
        (("potato", "t"), 2, 4),
    ),
    (
        (("blue", "kite"), "blue_kite", "blueKite"),
        (("soft", "rain"), "soft_rain", "softRain"),
        (("map", "tile", "size"), "map_tile_size", "mapTileSize"),
    ),
    (
        (("Reef",), "REEf", "reeF"),
        (("cIdEr",), "cider", "CIDER"),
        (("OliVe",), "olIVE", "OLive"),
    ),
    (
        (("-42",), "-52", "-2a"),
        (("100",), "144", "64"),
        (("254",), "376", "fe"),
    ),
    (
        (("a,b c",), ["a", "b c"], ["a,b", "c"]),
        (("jam pie,tin",), ["jam pie", "tin"], ["jam", "pie,tin"]),
        (('"x y",z',), ["x y", "z"], ["x y,z"]),
    ),
    (
        (("box/hat", "peg"), "box/peg", "box/hat/peg"),
        (("a/b/cat", "dog"), "a/b/dog", "a/b/cat/dog"),
        (("art/ink", "pen"), "art/pen", "art/ink/pen"),
    ),
    (
        (("r(ab)s(c)",), "ab", "ab)s(c"),
        (("d(x)(yz)",), "x", "x)(yz"),
        (("one(ox)and(elk)",), "ox", "ox)and(elk"),
    ),
    (
        (("2024-03-11",), "11/03/2024", "03/11/2024"),
        (("2025-12-06",), "06/12/2025", "12/06/2025"),
        (("2026-09-08",), "08/09/2026", "09/08/2026"),
    ),
    (
        (("Ivy <i@fog.test>",), "Ivy", "i@fog.test"),
        (("Pia <p@bay.test>",), "Pia", "p@bay.test"),
        (("Leo <l@elm.test>",), "Leo", "l@elm.test"),
    ),
    (
        (("fox on ice",), "xof no eci", "ice on fox"),
        (("dark sky",), "krad yks", "sky dark"),
        (("a long nap",), "a gnol pan", "nap long a"),
    ),
    (
        (("moss",), ["mo", "os", "ss"], ["mo", "ss"]),
        (("kite",), ["ki", "it", "te"], ["ki", "te"]),
        (("pond",), ["po", "on", "nd"], ["po", "nd"]),
    ),
    (
        (("aabbaa",), "a2b2a2", "a4b2"),
        (("ccddc",), "c2d2c1", "c3d2"),
        (("xyyxxz",), "x1y2x2z1", "x3y2z1"),
    ),
    (
        (("Az",), b"A\x00z\x00", b"\x00A\x00z"),
        (("k9",), b"k\x009\x00", b"\x00k\x009"),
        (("U!",), b"U\x00!\x00", b"\x00U\x00!"),
    ),
    (
        (("Ada", "Cole"), "Cole, Ada", "A. Cole"),
        (("Sam", "Reed"), "Reed, Sam", "S. Reed"),
        (("Maya", "Bennett"), "Bennett, Maya", "M. Bennett"),
    ),
    (
        (("ca?t", "cat", "cart"), "cart", "cat"),
        (("co?t", "coat", "cot"), "coat", "cot"),
        (("pa?n", "pan", "pawn"), "pawn", "pan"),
    ),
    (
        (("dew on stone",), "on", "stone"),
        (("silver blue sun",), "sun", "silver"),
        (("green tea",), "tea", "green"),
    ),
)


class MemoBindText(unittest.TestCase):
    def test_all_calls_against_manual_key(self):
        for (a, b, *rows), key in zip(entries(), _EXPECTED, strict=True):
            for row, expected in zip(rows, key, strict=True):
                with self.subTest(operators=(a, b), args=expected[0]):
                    self.assertIsInstance(row, tuple)
                    self.assertEqual(row, tuple(map(repr, expected)))
                    parsed = tuple(map(ast.literal_eval, row))
                    self.assertEqual(parsed, expected)
                    self.assertIs(type(parsed[1]), type(parsed[2]))

    def test_panel_integrity(self):
        items = entries()
        self.assertIsInstance(items, tuple)
        self.assertEqual(len(items), 16)
        self.assertEqual(items, entries())
        self.assertEqual(
            panel(memo_numbers.entries() + items, None)["runs"].shape, (32, 3, 3)
        )
        outputs = set()
        for item in items:
            self.assertIsInstance(item, tuple)
            self.assertEqual(len(item), 5)
            for name in item[:2]:
                self.assertTrue(name and name.isascii() and name.isprintable())
            self.assertEqual(
                len({type(ast.literal_eval(row[1])) for row in item[2:]}), 1
            )
            for x, a, b in item[2:]:
                self.assertIsInstance(ast.literal_eval(x), tuple)
                self.assertTrue(len(x) <= 28 and max(len(a), len(b)) <= 18)
                self.assertTrue(all(v.isascii() and v.isprintable() for v in (x, a, b)))
                outputs.update((a, b))
        self.assertEqual(len(outputs), 96)

    def test_separate_from_both_earlier_panels(self):
        items = entries()
        names = {name for item in items for name in item[:2]}
        inputs = {row[0] for item in items for row in item[2:]}
        self.assertEqual(len(names), 32)
        self.assertEqual(len(inputs), 48)
        for module in (memo_text, memo_numbers, learn_text, learn_numbers):
            with self.subTest(module=module.__name__):
                prior = module.entries()
                self.assertTrue(
                    names.isdisjoint(name for item in prior for name in item[:2])
                )
                self.assertTrue(
                    inputs.isdisjoint(row[0] for item in prior for row in item[2:])
                )


if __name__ == "__main__":
    unittest.main()
