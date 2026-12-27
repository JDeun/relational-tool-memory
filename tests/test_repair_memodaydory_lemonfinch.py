import unittest

import rtm_repair_memodaydory_lemonfinch as t


class Paired(unittest.TestCase):
    def test_degenerate(self):
        self.assertIsNone(t.needed(0, 0))
        self.assertEqual(t.needed(t.Q(1, 2), t.Q(1, 2)), 38)

    def test_known_time(self):
        self.assertEqual(t.moments((1, 0, 0)), (0, 0))
