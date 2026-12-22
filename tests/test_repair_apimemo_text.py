"""Check all 48 shared calls and both outputs against a hand-written key."""

import unittest

from rtm_repair_apibind_text import entries as previous
from rtm_repair_apimemo_text import entries

_EXPECTED = (
    (
        (("Sunset",), "sunset", "SUNSET"),
        (("Coral",), "coral", "CORAL"),
        (("Walnut",), "walnut", "WALNUT"),
    ),
    (
        (("sky-blue",), "Sky-Blue", "Sky-blue"),
        (("tea-pot",), "Tea-Pot", "Tea-pot"),
        (("rain-coat",), "Rain-Coat", "Rain-coat"),
    ),
    (
        (("..pond..", "."), "pond..", "..pond"),
        (("++tulip++", "+"), "tulip++", "++tulip"),
        (("**haze**", "*"), "haze**", "**haze"),
    ),
    (
        (("re-bag-re", "re"), "-bag-re", "re-bag-"),
        (("#sand#", "#"), "sand#", "#sand"),
        (("oak:oak", "oak"), ":oak", "oak:"),
    ),
    (
        (("a:b:c", ":", 1), ["a", "b:c"], ["a:b", "c"]),
        (("up.down.go", ".", 1), ["up", "down.go"], ["up.down", "go"]),
        (("x/y/z/w", "/", 1), ["x", "y/z/w"], ["x/y/z", "w"]),
    ),
    (
        (("k|l|m", "|"), ("k", "|", "l|m"), ("k|l", "|", "m")),
        (("q-r-s", "-"), ("q", "-", "r-s"), ("q-r", "-", "s")),
        (("u+v+w", "+"), ("u", "+", "v+w"), ("u+v", "+", "w")),
    ),
    (
        (("bay", 7, "."), "..bay..", "....bay"),
        (("leaf", 6, "-"), "-leaf-", "--leaf"),
        (("ray", 9, "+"), "+++ray+++", "++++++ray"),
    ),
    (
        (("ab123c",), "ab#c", "ab###c"),
        (("6red77",), "#red#", "#red##"),
        (("88k99",), "#k#", "##k##"),
    ),
    (
        (("a-a-a", "a", "b"), "b-a-a", "b-b-b"),
        (("cocoa", "o", "u"), "cucoa", "cucua"),
        (("p.q.r", ".", ":"), "p:q.r", "p:q:r"),
    ),
    (
        (("box/red.csv",), "box", "red.csv"),
        (("log/tea.md",), "log", "tea.md"),
        (("img/fir.png",), "img", "fir.png"),
    ),
    (
        (("src/./lib",), "src/lib", r"src\lib"),
        (("p/q/../r",), "p/r", r"p\r"),
        (("ui//icon",), "ui/icon", r"ui\icon"),
    ),
    (
        (("red+rose%21",), "red+rose!", "red rose!"),
        (("tea+cup%3F",), "tea+cup?", "tea cup?"),
        (("cold+air%2B",), "cold+air+", "cold air+"),
    ),
    (
        (("a&lt;b",), "a&amp;lt;b", "a<b"),
        (("x&gt;y",), "x&amp;gt;y", "x>y"),
        (("m&amp;n",), "m&amp;amp;n", "m&n"),
    ),
    (
        ((b"foo",), b"MZXW6===", b"Zm9v"),
        ((b"abc",), b"MFRGG===", b"YWJj"),
        ((b"bar",), b"MJQXE===", b"YmFy"),
    ),
    (
        (("  cove",), "cove", ">   cove"),
        (("  cloud",), "cloud", ">   cloud"),
        (("  tide",), "tide", ">   tide"),
    ),
    (
        (("AbCdE",), ["A", "C", "E"], ["b", "d"]),
        (("pQrSt",), ["Q", "S"], ["p", "r", "t"]),
        (("TuVxY",), ["T", "V", "Y"], ["u", "x"]),
    ),
)


class ApiMemoText(unittest.TestCase):
    def test_all_outputs_and_argument_tuples(self):
        old = [call for row in previous() for call in row[:2]]
        for (first, second, *rows), manual in zip(entries(), _EXPECTED, strict=True):
            for got, (args, a, b) in zip(rows, manual, strict=True):
                with self.subTest(operations=(first, second), args=args):
                    self.assertIs(type(a), type(b))
                    self.assertNotEqual(a, b)
                    self.assertEqual(got, (repr(args), repr(a), repr(b)))
                    arguments = "(" + ", ".join(map(repr, args)) + ")"
                    self.assertFalse(any(call.endswith(arguments) for call in old))

    def test_literal_integrity_and_stability(self):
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
                self.assertNotIn(name, names)
                names.add(name)
            for row in item[2:]:
                for text, limit in zip(row, (28, 18, 18), strict=True):
                    self.assertTrue(0 < len(text) <= limit)
                    self.assertTrue(text.isascii() and text.isprintable())
                inputs.add(row[0])
                outputs.update(row[1:])
        self.assertEqual(len(inputs), 48)
        self.assertEqual(len(outputs), 96)
