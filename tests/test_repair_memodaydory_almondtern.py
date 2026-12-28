import unittest

import rtm_repair_memodaydory_almondtern as f


class Ternary(unittest.TestCase):
    def test_masks(self):
        for k in f.KEYS:
            a, b, c = f.weight(k)
            for y in (-1, 0, 1):
                self.assertEqual(a + b * y + c * y * y, int(k is None or k == y))

    def test_impossible(self):
        self.assertIsNone(f.normalize([0, 0]))
