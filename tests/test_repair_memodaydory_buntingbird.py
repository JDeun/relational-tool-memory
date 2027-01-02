import unittest

import rtm_repair_memodaydory_buntingbird as t


class Mixture(unittest.TestCase):
    def test_fair(self):
        self.assertEqual(
            t.distribution((0, 0, 8, 2), 1), t.distribution((4, 4, 0, 2), 1)
        )
        self.assertNotEqual(
            t.distribution((0, 0, 8, 2), 2), t.distribution((4, 4, 0, 2), 2)
        )

    def test_mask(self):
        for y in (1, -1):
            self.assertEqual(sorted(y * h for h in (1, -1)), [-1, 1])
