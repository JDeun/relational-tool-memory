import unittest

import rtm_repair_memodaydory_gingermartin as t


class Delay(unittest.TestCase):
    def test_eight(self):
        self.assertEqual(t.crossing(6, 6, 7), [["0", "7"]])
        self.assertEqual(t.Q(t.crossing(6, 6, 8)[0][0]), t.Q(3, 10) ** 8)
