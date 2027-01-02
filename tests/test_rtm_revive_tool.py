import unicodedata
import unittest

from rtm_revive_tool import PROBE, call, strings, table


class ToolTests(unittest.TestCase):
    def test_explicit_flags(self):
        self.assertEqual(call(0, "A é 가中나 x-y"), ("A", "é", "가中나", "x-y"))
        self.assertEqual(
            call(15, PROBE),
            ("a", "e", "\u1100\u1161", "中", "\u1102\u1161", "x", "-", "y"),
        )

    def test_effects_including_hangul_decomposition(self):
        for i, key in enumerate(strings[:4]):
            self.assertNotEqual(call(0, key), call(1 << i, key))
            if i == 2:
                self.assertEqual(call(2, key), (unicodedata.normalize("NFD", key),))
                self.assertEqual(len(set(table(key))), 4)
            else:
                self.assertEqual(call(0, key), call(15 ^ (1 << i), key))

    def test_exhaustive_shape(self):
        self.assertEqual(len(table(PROBE)), 16)
        for i in (-1, 16):
            with self.assertRaises(ValueError):
                call(i, PROBE)
