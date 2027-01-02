import unittest

import rtm_repair_memodaydory_ospreyhawk as d


class Cost(unittest.TestCase):
    def test_top(self):
        self.assertEqual(d.policy((7, 1, 1, 1), (1, 2, 3, 3)), 1)
        self.assertTrue(d.done((4, 2, 2, 2), (0, -1, -1, -1)))
