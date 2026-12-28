import unittest

import rtm_repair_memodaydory_seaglassjay as r


class Cap(unittest.TestCase):
    def test_endpoints(self):
        states = [[2 * (i + 1), None, 0.0] for i in range(24)]
        self.assertIs(r.limit(states), states[7])
        for s in states:
            s[2] = 0.001
        self.assertIs(r.limit(states), states[10])

    def test_inclusive(self):
        states = [[2 * (i + 1), None, 0.001] for i in range(24)]
        states[9][2] = 0.00015
        self.assertIs(r.limit(states), states[9])
