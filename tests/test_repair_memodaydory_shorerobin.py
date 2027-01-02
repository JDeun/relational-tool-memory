import unittest

import rtm_repair_memodaydory_shorerobin as s


class Wires(unittest.TestCase):
    def test_last(self):
        h = (0, 4, 3, 1, 0, 1)
        self.assertEqual(s.recover(5, {x: s.f(h, x) for x in s.panel(5)}), h)
        self.assertEqual(len(s.hypotheses(5)), 240)
