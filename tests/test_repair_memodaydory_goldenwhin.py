import unittest

import rtm_repair_memodaydory_goldenwhin as t


class Alias(unittest.TestCase):
    def test_full(self):
        c = t.case(5, 0)
        self.assertGreater(c["different"], 0)
        self.assertIsNone(c["minimum"])

    def test_requested(self):
        self.assertEqual(t.case(5, 1)["remaining"][-1], 0)
