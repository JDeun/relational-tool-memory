import unittest

import rtm_repair_memodaydory_turquoisejay as t


class Reads(unittest.TestCase):
    def test_shared(self):
        self.assertEqual(t.raw(3).bit_count(), 3)
        self.assertEqual(t.raw(5).bit_count(), 4)

    def test_one(self):
        p, _, _, _ = t.solve([j & 1 for j in range(32)], [1] * 32)
        self.assertTrue(all(m == 3 for _, m in p))
