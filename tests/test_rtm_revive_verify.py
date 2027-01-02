import unittest

from rtm_revive_verify import label, unpack


class VerifyTest(unittest.TestCase):
    def test_stream(self):
        old = [[0] * 4] * 3 + [[15] * 4]
        self.assertEqual(label(old, [15] * 4), "stay")
        self.assertEqual(label(old, [0] * 4), "return")
        self.assertEqual(label(old, [1] * 4), "partial")
        self.assertEqual(label(old, [1, 2, 3, 4]), "novel")

    def test_pack(self):
        self.assertEqual(
            unpack([1, 35, 69, 103, 137, 171, 205, 239])[-1], [12, 13, 14, 15]
        )
        with self.assertRaises(ValueError):
            unpack([256] * 8)
