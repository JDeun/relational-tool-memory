"""Hand-derived answers and separation checks for the held-out text panel."""

import ast
import unittest

from rtm_repair_apimemo_numeric import entries as earlier_numeric
from rtm_repair_apimemo_text import entries as earlier_text
from rtm_repair_memolearn_text import entries

_EXPECTED = (
    (
        (("moth",), "htom", "hmot"),
        (("plume",), "emulp", "elmpu"),
        (("acorn",), "nroca", "acnor"),
    ),
    (
        (("velvet", 2), "lvetve", "etvelv"),
        (("cabin", 1), "abinc", "ncabi"),
        (("blanket", 3), "nketbla", "ketblan"),
    ),
    (
        (("kitten",), "kte", "itn"),
        (("zipper",), "zpe", "ipr"),
        (("tunnel",), "tne", "unl"),
    ),
    (
        (("arc", "dew"), "adrecw", "arcdew"),
        (("sun", "fog"), "sfuong", "sunfog"),
        (("braid", "curls"), "bcruarilds", "braidcurls"),
    ),
    (
        (("pepper",), "per", "peper"),
        (("bamboo",), "bamo", "bambo"),
        (("seesaw",), "seaw", "sesaw"),
    ),
    (
        (("seafoam", "seabream"), "sea", "am"),
        (("carpool", "carol"), "car", "ol"),
        (("sunrise", "sunwise"), "sun", "ise"),
    ),
    (
        (("//birch.dev/nut",), "birch.dev", "/nut"),
        (("//dune.io/wind",), "dune.io", "/wind"),
        (("//reed.net/rush",), "reed.net", "/rush"),
    ),
    (
        (("cycle.tar.gz",), "cycle.tar", ".gz"),
        (("nap.map.svg",), "nap.map", ".svg"),
        (("wren.en.txt",), "wren.en", ".txt"),
    ),
    (
        (("736b79",), "sky", "373336623739"),
        (("666f78",), "fox", "363636663738"),
        (("6f776c",), "owl", "366637373663"),
    ),
    (
        (("one two six", 7), "one two\nsix", "one..."),
        (("blue ink pen", 8), "blue ink\npen", "blue..."),
        (("up the hill", 6), "up the\nhill", "up..."),
    ),
    (
        (("a+b?",), r"a\+b\?", "'a+b?'"),
        (("x*y!",), r"x\*y!", "'x*y!'"),
        (("f(z)",), r"f\(z\)", "'f(z)'"),
    ),
    (
        (("oat milk",), '"oat milk"', "'oat milk'"),
        (("north",), '"north"', "'north'"),
        (("rainbow",), '"rainbow"', "'rainbow'"),
    ),
    (
        (("tall", "blue", "sky"), "tbs", "ley"),
        (("wild", "red", "fox"), "wrf", "ddx"),
        (("warm", "oak", "den"), "wod", "mkn"),
    ),
    (
        (("abbccc", "bcd"), "bc", "abcc"),
        (("ddeeef", "deey"), "dee", "def"),
        (("ghiiij", "hhii"), "hii", "gij"),
    ),
    (
        (("bee42",), "bee", "42"),
        (("wax7b",), "wax", "7b"),
        (("jun_12",), "jun", "_12"),
    ),
    (
        (("abcd", "acdb"), "cd", "a"),
        (("stole", "solez"), "ole", "s"),
        (("rainbow", "trainow"), "rain", "ow"),
    ),
)


class MemoLearnText(unittest.TestCase):
    def test_manual_key(self):
        for (a, b, *rows), key in zip(entries(), _EXPECTED, strict=True):
            for row, expected in zip(rows, key, strict=True):
                with self.subTest(operators=(a, b), args=expected[0]):
                    self.assertEqual(row, tuple(map(repr, expected)))
                    self.assertEqual(tuple(map(ast.literal_eval, row)), expected)

    def test_contract_and_separation(self):
        items = entries()
        self.assertIsInstance(items, tuple)
        self.assertEqual(len(items), 16)
        self.assertEqual(items, entries())
        names, inputs, outputs = set(), set(), set()
        for item in items:
            self.assertIsInstance(item, tuple)
            self.assertEqual(len(item), 5)
            for name in item[:2]:
                self.assertTrue(name and name.isascii() and name.isprintable())
                names.add(name)
            for row in item[2:]:
                self.assertIsInstance(row, tuple)
                for value, limit in zip(row, (28, 18, 18), strict=True):
                    self.assertTrue(0 < len(value) <= limit)
                    self.assertTrue(value.isascii() and value.isprintable())
                args, a, b = map(ast.literal_eval, row)
                self.assertIsInstance(args, tuple)
                self.assertIs(type(a), str)
                self.assertIs(type(b), str)
                self.assertNotEqual(a, b)
                inputs.add(row[0])
                outputs.update(row[1:])
        self.assertEqual(len(names), 32)
        self.assertEqual(len(inputs), 48)
        self.assertEqual(len(outputs), 96)
        old = earlier_numeric() + earlier_text()
        self.assertTrue(names.isdisjoint(name for item in old for name in item[:2]))
        self.assertTrue(inputs.isdisjoint(row[0] for item in old for row in item[2:]))


if __name__ == "__main__":
    unittest.main()
