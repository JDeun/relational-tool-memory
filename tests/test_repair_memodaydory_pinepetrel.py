import unittest

import rtm_repair_memodaydory_pinepetrel as t


class Junction(unittest.TestCase):
    def test_cross(self):
        r = [(3, 12), (5, 10), (6, 9)]
        self.assertEqual(len({t.incidence(4, v) for v in r}), 1)
        self.assertEqual(t.recover(4, r), 2)
