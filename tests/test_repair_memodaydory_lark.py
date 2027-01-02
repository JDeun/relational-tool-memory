import unittest

import rtm_repair_memodaydory_lark as l


class Lark(unittest.TestCase):
    def test_unique(self):
        with self.assertRaises(ValueError):
            l.panel([3, 3], 2)

    def test_toy(self):
        self.assertEqual(l.panel([11], 2)[0]["fit"]["counts"], [2] * 16)
