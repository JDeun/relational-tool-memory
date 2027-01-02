import unittest

from rtm_revive_tool import PROBE, call, strings, table


class ToolTests(unittest.TestCase):
    def test_explicit_flags(self):
        self.assertEqual(call(0, "A é 가中나 x-y"), ("A", "é", "가中나", "x-y"))
        self.assertEqual(call(15, PROBE), ("a", "e", "가", "中", "나", "x", "-", "y"))

    def test_single_effect(self):
        for i, key in enumerate(strings[:4]):
            self.assertNotEqual(call(0, key), call(1 << i, key))
            self.assertEqual(call(0, key), call(15 ^ (1 << i), key))

    def test_exhaustive_shape(self):
        self.assertEqual(len(table(PROBE)), 16)
        for i in (-1, 16):
            with self.assertRaises(ValueError):
                call(i, PROBE)
