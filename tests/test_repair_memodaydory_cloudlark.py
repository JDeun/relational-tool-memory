import unittest

import rtm_repair_memodaydory_cloudlark as c


class Minimize(unittest.TestCase):
    def test_leaf(self):
        r = c.study(2)["rows"][-1]
        self.assertEqual(r["now"], r["classes"])
        self.assertEqual(r["states"], 36)

    def test_merge(self):
        self.assertEqual(
            c.key(((0, 2), (1, 0), (3, 0), (0, 0)), 1),
            c.key(((3, 0), (0, 0), (1, 0), (0, 2)), 2),
        )
