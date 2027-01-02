import unittest

import rtm_repair_memodaydory_rowanowl as r


class Directions(unittest.TestCase):
    def test_rows(self):
        self.assertEqual(r.rank([[0, 2, 0], [1, 2, 3], [1, 4, 3], [0, 0, 0]]), 2)

    def test_signal(self):
        self.assertEqual(r.coefficient("XPP", "X"), r.F * r.P**2)
        self.assertEqual(r.coefficient("XY", "X"), 0)
