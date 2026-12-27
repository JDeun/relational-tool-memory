import unittest

import rtm_repair_memodaydory_ternhawk as t


class Probabilities(unittest.TestCase):
    def test_event(self):
        self.assertEqual(t.state([(0, 1)], 1)[:5], (32, 1, 7, 4, 4))
        self.assertEqual(t.state([(0, 1)], 1, (0, 0))[:3], (32, 8, 0))
        self.assertEqual(t.classes(8, 1), 9)
        self.assertEqual(t.classes(8, 4), 1)
